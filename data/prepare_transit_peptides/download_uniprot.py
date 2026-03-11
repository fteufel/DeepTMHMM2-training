"""
Scrupt that queries UniProt for TPs.
"""

import pandas as pd
import os
import time
from deeptmhmm2.utils.dataset import parse_threeline_fasta

TP_SYMBOL = '>'

# provide TM filtering data here to remove any TM proteins that show up in the query.
TM_DATA = None # '../raw/alpha_06_06_2024.3line'

base_query_url = 'https://rest.uniprot.org/uniprotkb/stream?fields=accession%2Creviewed%2Cid%2Cprotein_name%2Cfragment%2Cft_signal%2Cft_transit%2Cft_transmem%2Ccc_subcellular_location%2Csequence&format=tsv&query='

UNIPROT_TM_STATUS_INACCURATE = [
    'O95178', # see 5XTC
    'P13192', # see 7EW6
    'Q6C9E6' # ATP synthase subunit f, like e.g. Q28851
    'Q3E870', # Q3E870 SDH7B, part of mem complex, individual chain not clear. No ref for peripheral.
    'O95831'
]

def parse_df(df):
    df = df.copy()
    df['tp_type'] = ''
    df['tp_end'] = None
    df['needs_manual_check'] = False
    df['evidence'] = ''

    for idx, row in df.iterrows():
        tp_annot = row['Transit peptide'].split(';')

        # special case: luTPs will have a cTP and an luTP annotated.
        # need to skip the cTP to get the correct end.
        if ' /note="Thylakoid"' in tp_annot:
            # find the idx of the note, prev. segment has the coordinates
            note_idx = tp_annot.index(' /note="Thylakoid"')
            end = tp_annot[note_idx-1].removeprefix('TRANSIT ').split('..')[1]
            tp_type = 'Thylakoid'

            # need to handle case where there is no evidence for the luTP.
            if len(tp_annot) == note_idx+1:
                evidence = 'No evidence'
            else:
                evidence = tp_annot[note_idx+1].removeprefix(' /evidence="').split('|')[0]
        
        # other special case: multiple TPs annotated ( ==multiple /note="...") in list
        elif len([x for x in tp_annot if x.startswith(' /note')]) > 1:
            print('Multi - please check and fix manually in output:', row['Entry'], row['Transit peptide'])
            df.at[idx, 'needs_manual_check'] = True
            end = tp_annot[0].removeprefix('TRANSIT ').split('..')[1]
            tp_type = tp_annot[1].removeprefix(' /note=').strip('"')
            evidence = tp_annot[2].removeprefix(' /evidence="').split('|')[0]

        else:
            end = tp_annot[0].removeprefix('TRANSIT ').split('..')[1]
            tp_type = tp_annot[1].removeprefix(' /note=').strip('"')
            evidence = tp_annot[2].removeprefix(' /evidence="').split('|')[0]
        
        df.at[idx, 'tp_end'] = end
        df.at[idx, 'tp_type'] = tp_type
        df.at[idx, 'evidence'] = evidence

    return df

# get overrides ready
#      name                                           sequence type  end        status
df_override = pd.read_json('overrides.json')


# 1. get experimental transit peptides. these will make up our non-TM TP training dataset.
# just grab all of them
query = '(ft_transit_exp:*) NOT (ft_transmem:*)' #'(ft_transit_exp:*)'

df = pd.read_csv(base_query_url + query.replace(" ", "%20"), sep='\t')
# dump raw with date timestamp
os.makedirs('raw', exist_ok=True)
df.to_csv('raw/transit_exp_uniprot_' + time.strftime('%Y%m%d') + '.tsv', sep='\t', index=False)

df = parse_df(df)
# basic QC - we don't want "?" as the end coordinate.
df = df[df['tp_end'] != '?']

# no peroxisome, Hydrogenosome, Glyoxysome
df = df.loc[df['tp_type'] != 'Peroxisome']
df = df.loc[df['tp_type'] != 'Hydrogenosome']
df = df.loc[df['tp_type'] != 'Glyoxysome']
df = df.loc[df['tp_type'] != 'Apicoplast']
df = df.loc[df['tp_type'] != 'Cyanelle']

# no fragments
df = df.loc[df['Fragment'] != 'fragment']


# prepare labeled sequences - use letter TP_SMYBOL for TP, followed by U
df['label'] = ''
for idx, row in df.iterrows():
    seq = row['Sequence']
    end = int(row['tp_end'])
    undetermined_symbol = 'U' if row['Entry'] in UNIPROT_TM_STATUS_INACCURATE else 'u'
    label = [TP_SYMBOL] * end + [undetermined_symbol] * (len(seq) - end)
    label = ''.join(label)
    df.at[idx, 'label'] = ''.join(label)

# add overrides
for idx, row in df_override.iterrows():
    if row['status'] == 'experimental':
        if row['name'] in df['Entry'].values:
            # drop the old entry in order to replace it with the override
            df = df[df['Entry'] != row['name']]
        
        undetermined_symbol = 'U' if row['name'] in UNIPROT_TM_STATUS_INACCURATE else 'u'
        label = [TP_SYMBOL] * row['end'] + [undetermined_symbol] * (len(row['sequence']) - row['end'])
        new_row = pd.DataFrame([{'Entry': row['name'], 'tp_type': row['type'], 'tp_end': row['end'], 'Sequence': row['sequence'], 'label': ''.join(label)}])
        df = pd.concat([df, new_row], ignore_index=True)

df[['Entry', 'tp_type', 'tp_end', 'needs_manual_check', 'evidence', 'Sequence', 'label' ]].to_csv("experimental_tps.csv", index=False)

# prepare TP type categorizations (for balancing the partitions)
tp_type_dict = {
    'Chloroplast': 'cTP',
    'Mitochondrion': 'mTP',
    'Thylakoid': 'luTP',
    'Chloroplast and mitochondrion': 'cTP', # just keep the first one
    'Amyloplast': 'cTP',
    'Chloroplast and chromoplast': 'cTP',
    'Chromoplast': 'cTP',
}

# filter out stuff that is in the alpha set already.
# we don't want to double these.
if TM_DATA is not None:
    alpha_headers, _, _ = parse_threeline_fasta(TM_DATA)
    alpha_ids = [x.split('|')[0][1:] for x in alpha_headers]
    df = df[~df['Entry'].isin(alpha_ids)]


# three-line fasta
with open('experimental_tps.fasta', 'w') as f:
    for idx, row in df.iterrows():
        type_code = tp_type_dict[row['tp_type']]
        f.write(f'>{row["Entry"]}|{type_code}\n{row["Sequence"]}\n{row["label"]}\n')

query = '(ft_transit:*)'
df = pd.read_csv(base_query_url + query, sep='\t')
# dump raw with date timestamp
df.to_csv('raw/transit_all_uniprot_' + time.strftime('%Y%m%d') + '.tsv', sep='\t', index=False)

# filter to only experimental and manual annotations
selection = (
    df['Transit peptide'].str.contains(' /evidence="ECO:0000269') |
    df['Transit peptide'].str.contains(' /evidence="ECO:0000303') | 
    df['Transit peptide'].str.contains(' /evidence="ECO:0000305') | 
    df['Transit peptide'].str.contains(' /evidence="ECO:0000250') | 
    df['Transit peptide'].str.contains(' /evidence="ECO:0000255') |
    df['Transit peptide'].str.contains(' /evidence="ECO:0007744') # combined experimental-computational evidence, manual curation.
)
df = df.loc[selection]
df = parse_df(df)

# no peroxisome, Hydrogenosome, Glyoxysome
df = df.loc[df['tp_type'] != 'Peroxisome']
df = df.loc[df['tp_type'] != 'Hydrogenosome']
df = df.loc[df['tp_type'] != 'Glyoxysome']
df = df.loc[df['tp_type'] != 'Apicoplast']
df = df.loc[df['tp_type'] != 'Cyanelle']

for idx, row in df_override.iterrows():
    if row['status'] == 'manual' or row['status'] == 'experimental':
        if row['name'] in df['Entry'].values:
            # drop the old entry in order to replace it with the override
            df = df[df['Entry'] != row['name']]
        label = [TP_SYMBOL] * row['end'] + ['u'] * (len(row['sequence']) - row['end'])
        evidence = 'ECO:0000269' if row['status'] == 'experimental' else 'ECO:0000303'
        new_row = pd.DataFrame([{'Entry': row['name'], 'tp_type': row['type'], 'tp_end': row['end'], 'Sequence': row['sequence'], 'evidence': evidence, 'label': ''.join(label)}])
        df = pd.concat([df, new_row], ignore_index=True)
    if row['status'] == 'wrong':
        # clean up wrong manual TPs. (i.e. when we have structural evidence that sequence is actually there in mature)
        if row['name'] in df['Entry'].values:
            df = df[df['Entry'] != row['name']]
        print('Dropped incorrect ' + row['name'])


df[['Entry', 'tp_type', 'tp_end', 'needs_manual_check', 'evidence']].to_csv("manual_tps.csv", index=False)