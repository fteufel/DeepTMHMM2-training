# Retrieve experimentally validated soluble proteins from Uniprot.
# UP no longer supports simple REST API queries that resolve evidence levels.
# Have to use sparql endpoint.
# The below sparql query: 
# - selects proteins with subcellular locations in cytoplasm, nucleus, peroxisome, plastid, mitochondrion
# - selects proteins with evidence code ECO:0000269 (experimental evidence)
# - filters out proteins with subcellular locations in membrane, single and multi-pass membrane proteins
# - filters out fragments
# - filters out proteins with signal peptides, transit peptides and transmembrane regions
# the latter three conditions do not make use of any evidence code selection - anything counts as negative evidence.

# plastid and mitochondrion are then used for filtering out relevant multiloc proteins from the dataset.
# We also remove some studies that have an experimental evidence code but are high-throughput and 
# potentially introduce noise due to lower confidence in individual protein localization compared to studies 
# that describe a single protein.


import pandas as pd
import os
import time
from deeptmhmm2.utils.dataset import parse_threeline_fasta
from SPARQLWrapper import SPARQLWrapper, CSV
from hashlib import md5
from io import StringIO

# if this is false, the script will use cached query results if available.
RERUN_SPARQL = False

MAX_LEN = 4000

# provide experimental tm/sp datasets
# here to filter query results and remove
CROSSCHECK_FILES = [
]

# SignalP locations: 
# Cytoplasm [SL-0086]
# Nucleus [SL-0191]
# Mitochondrion [SL-0173]
# Plastid [SL-0209]
# Peroxisome [SL-0204]

# TargetP locations:
# Nucleus [SL-0191]
# Cytoplasm [SL-0086]
# Plasma membrane

query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue ?source
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence code we want (experimental)
    SELECT DISTINCT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence ?source WHERE {
      ?protein a up:Protein . 
      ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      ?component up:cellularComponent ?componentLabel .
      ?componentLabel skos:prefLabel ?componentLabelPrefLabel .
      ?statement rdf:type rdf:Statement ;
                 rdf:subject ?component ;
                 rdf:predicate up:cellularComponent ;
                 rdf:object ?componentLabel ;
                 up:attribution ?attribution .

      ?attribution up:evidence ?evidence .
      ?attribution up:source ?source .
      
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/86>,   # cytoplasm
          <http://purl.uniprot.org/locations/191>,  # nucleus
          # <http://purl.uniprot.org/locations/173>,  # mitochondrion
          # <http://purl.uniprot.org/locations/209>,  # plastid
          <http://purl.uniprot.org/locations/204>)) # peroxisome
      FILTER (?evidence = <http://purl.obolibrary.org/obo/ECO_0000269>)
    }
  }
  FILTER NOT EXISTS {
    # remove proteins that have the subcellular locations we don't want
    SELECT ?protein WHERE {
      ?protein a up:Protein . 
      ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      ?component up:cellularComponent ?componentLabel .
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/9904>, 
          <http://purl.uniprot.org/locations/9905>, 
          <http://purl.uniprot.org/locations/9906>, 
          <http://purl.uniprot.org/locations/9907>, 
          <http://purl.uniprot.org/locations/9908>, 
          <http://purl.uniprot.org/locations/9909>,
          <http://purl.uniprot.org/locations/173>,
          <http://purl.uniprot.org/locations/170>,
          <http://purl.uniprot.org/locations/168>,
          <http://purl.uniprot.org/locations/209>,
          <http://purl.uniprot.org/locations/243>, # secreted - risk of undetected SPs. E.g. Q59HN7
          <http://purl.uniprot.org/locations/39>, # Cell membrane - some only have annotations for this, but not singlepass/multipass
          <http://purl.uniprot.org/locations/37>, # Cell inner membrane - some only have annotations for this, but not singlepass/multipass
          # avoid peripheral membrane proteins, as these might have interfacial helices.
          <http://purl.uniprot.org/locations/162> # just "membrane".
        ))
    }
  }
  ?protein up:sequence ?sequence .
  ?sequence rdf:value ?sequenceValue .
  FILTER NOT EXISTS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  FILTER NOT EXISTS {
    # remove proteins with transmembrane regions, signal peptides, transit peptides
    ?protein up:annotation ?annotation .
    ?annotation rdf:type ?annotationType .
    FILTER (?annotationType IN (
        up:Transmembrane_Annotation, 
        up:Transit_Peptide_Annotation, 
        up:Signal_Peptide_Annotation,
        up:Intramembrane_Annotation
      ))
  }
}
"""

sparql = SPARQLWrapper("https://sparql.uniprot.org/sparql")
sparql.setReturnFormat(CSV)

h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))

    df.to_csv(f'raw/{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/{h}.csv')


bad_loc_prots = df[df[' componentLabelPrefLabel'].isin(['Mitochondrion', 'Plastid'])]['protein'].unique()
df = df[~df['protein'].isin(bad_loc_prots)]
df = df.drop_duplicates(subset=['protein'])

df['Entry'] = df['protein'].str.split('/').str[-1]
df['Sequence'] = df[' sequenceValue']

count_before = len(df)

# filter high throughput experiments that do not have strong individual evidence for the proteins
# Large-scale screening of intracellular protein localization in living fission yeast cells by the use of a GFP-fusion genomic DNA library.
df = df.loc[df[' source'] !=  "http://purl.uniprot.org/citations/10759889"]
# ORFeome cloning and global analysis of protein localization in the fission yeast Schizosaccharomyces pombe.
df = df.loc[df[' source'] !=  "http://purl.uniprot.org/citations/16823372"]
# Global analysis of protein localization in budding yeast.
# df = df.loc[df[' source'] !=  "htt p://purl.uniprot.org/citations/14562095"]


print(f'Dropped {count_before - len(df)} hits from high-throughput experiments.')

count_before = len(df)
# filter out proteins that are too long
df = df[df['Sequence'].str.len() <= MAX_LEN]
print(f'Dropped {count_before - len(df)} hits that were too long.')

# sanity: crosscheck against TM and SP datasets, drop hits
count_before = len(df)
for file in CROSSCHECK_FILES:
    headers, _, _ = parse_threeline_fasta(file)
    ids = [x.split('|')[0][1:] for x in headers]
    df = df[~df['Entry'].isin(ids)]

print(f'Dropped {count_before - len(df)} hits that were also in TM or SP datasets.')

# crosscheck against TP uniprot overrides
count_before = len(df)
df_override = pd.read_json('../prepare_transit_peptides/overrides.json')
df = df[~df['Entry'].isin(df_override['name'])]
print(f'Dropped {count_before - len(df)} hits that were also in TP overrides.')

# make all-I labels and write as 3-line fasta
with open('soluble_uniprot.fasta', 'w') as f:
    for idx, row in df.iterrows():
        label = 'I' * len(row['Sequence'])
        f.write(f'>{row["Entry"]}|SOLUBLE\n{row["Sequence"]}\n{label}\n')
