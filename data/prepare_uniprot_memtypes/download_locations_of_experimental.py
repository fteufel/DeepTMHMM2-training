import pandas as pd
import os
from io import StringIO
from SPARQLWrapper import SPARQLWrapper, CSV
from deeptmhmm2.utils.dataset import parse_threeline_fasta
from tqdm.auto import tqdm
import json

RERUN_SPARQL = False # whether to rerun SPARQL queries or access cache if available


headers, _, _ = parse_threeline_fasta('../raw/alpha.3line')
protein_ids = [i.split('|')[0][1:] for i in headers]

headers_beta, _, _ = parse_threeline_fasta('../raw/beta.3line')
protein_ids_beta = [i.split('|')[0][1:] for i in headers_beta]
protein_ids += protein_ids_beta
headers += headers_beta

sparql = SPARQLWrapper("https://sparql.uniprot.org/sparql")
sparql.setReturnFormat(CSV)

def chunk_list(lst, chunk_size):
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]


if RERUN_SPARQL or not os.path.exists(f'raw/up_labels_for_experimental.csv'):
    chunk_size = 10  # Adjust chunk size as needed
    all_results = []
    for chunk in tqdm(chunk_list(protein_ids, chunk_size)):
        values_clause = " ".join(f"<http://purl.uniprot.org/uniprot/{pid}>" for pid in chunk)
        
        query = ("""
                 
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?domain ?gram_classification
WHERE 
{
    {
        SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence ?domain ?gram_classification
        WHERE {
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
            VALUES ?protein {
            """
                 + values_clause + "}"
            +
            # add the taxnomoy and gram classification to the query
            """

            # Define broader domain classification
            OPTIONAL {
              ?protein up:organism ?organism .
              BIND(
                IF (EXISTS { ?organism rdfs:subClassOf taxon:2157 }, "Archaea",
                IF (EXISTS { ?organism rdfs:subClassOf taxon:2759 }, "Eukarya",
                IF (EXISTS { ?organism rdfs:subClassOf taxon:10239 }, "Viruses",
                IF (EXISTS { ?organism rdfs:subClassOf taxon:2 }, "Bacteria", "Unknown")))) AS ?domain
              )
              
              # Define Gram classification
              BIND(
                IF (EXISTS { 
                  ?organism rdfs:subClassOf taxon:1239 .
                  FILTER NOT EXISTS { ?organism rdfs:subClassOf taxon:53433 } .
                  FILTER NOT EXISTS { ?organism rdfs:subClassOf taxon:909932 } 
                }, "Gram-positive",
                IF (EXISTS { ?organism rdfs:subClassOf taxon:201174 }, "Gram-positive",
                IF (EXISTS { ?organism rdfs:subClassOf taxon:200918 }, "Gram-positive",
                IF (EXISTS { ?organism rdfs:subClassOf taxon:200795 }, "Gram-positive",
                IF (EXISTS { ?organism rdfs:subClassOf taxon:95818 }, "Gram-positive",
                IF (EXISTS { ?organism rdfs:subClassOf taxon:544448 }, "Gram-positive",
                IF (EXISTS { ?organism rdfs:subClassOf taxon:2 }, "Gram-negative", "Unknown")
                )))))) AS ?gram_classification
        )
            }
        }
    }
}
ORDER BY ?protein ?componentLabelPrefLabel ?evidence
"""
        )

        sparql.setQuery(query)
        results = sparql.query().convert()
        df = pd.read_csv(StringIO(results.decode('utf-8')))
        df['Entry'] = df['protein'].str.split('/').str[-1]
        
        all_results.append(df)

    df = pd.concat(all_results)
    df['evidence_code'] = df[' evidence'].str.split('/').str[-1]
    df['location'] = df[' componentLabelPrefLabel']

    df['group'] = df[' domain']
    df.loc[df[' gram_classification'] == 'Gram-positive', 'group'] = 'Gram-positive'
    df.loc[df[' gram_classification'] == 'Gram-negative', 'group'] = 'Gram-negative'
    df = df[['Entry', 'location', 'evidence_code', 'group']]
    df.to_csv('raw/up_labels_for_experimental.csv', index=False)
else:
    df = pd.read_csv('raw/up_labels_for_experimental.csv')


LOCATION_MAP = {
    'Chloroplast thylakoid membrane': 'Thylakoid membrane',
    'Cellular chromatophore membrane': 'Thylakoid membrane',
    'Virion membrane': 'Viral membrane',
    'Mitochondrion inner membrane': 'Mitochondrial inner membrane',
    'Basolateral cell membrane': 'Eukaryotic plasma membrane',
    'Lateral cell membrane': 'Eukaryotic plasma membrane',
    'Cellular thylakoid membrane': 'Thylakoid membrane',
    'trans-Golgi network membrane': 'Golgi membrane',
    'Nucleus inner membrane' : 'Nuclear inner membrane', 
    'Endoplasmic reticulum membrane': 'Endoplasmic reticulum membrane',
    'Clathrin-coated vesicle membrane': 'Vesicle membrane',
    'Golgi apparatus membrane': 'Golgi membrane',
    'Late endosome membrane' : 'Endosome membrane',
    'Flagellum membrane' : 'Eukaryotic plasma membrane', # checked uniprot, is for eukaryotes.
    'Apical cell membrane': 'Eukaryotic plasma membrane',
    'Mitochondrion': 'Mitochondrial inner membrane',
    'Mitochondrion membrane': 'Mitochondrial inner membrane',
    'Sarcolemma' : 'Eukaryotic plasma membrane',
    'Caveola' : 'Eukaryotic plasma membrane',
    'T-tubule' : 'Eukaryotic plasma membrane',
    'Sarcoplasmic reticulum membrane' : 'Endoplasmic reticulum membrane',
    'Lysosome membrane' : 'Lysosome membrane',
    'Ruffle membrane' : 'Eukaryotic plasma membrane',
    'Chloroplast outer membrane' : 'Chloroplast outer membrane',
    'Mitochondrion outer membrane' : 'Mitochondrial outer membrane', 
    'Nucleus membrane' : 'Nuclear inner membrane',
    'Nucleus outer membrane' : 'Nucleus outer membrane',
    'Endosome' : 'Endosome membrane',
    'Postsynaptic cell membrane' : 'Eukaryotic plasma membrane',
    'Endoplasmic reticulum' : 'Endoplasmic reticulum membrane',
    'Cyanelle thylakoid membrane': 'Thylakoid membrane',
    'Synaptic vesicle membrane' : 'Vesicle membrane',
    'Virion' : 'Viral membrane',
    'Mitochondrion matrix' : 'Mitochondrial inner membrane',
    'Cytoplasmic vesicle' : 'Vesicle membrane',
    'Nucleus envelope' : 'Nuclear inner membrane',
    'Rough endoplasmic reticulum membrane' : 'Endoplasmic reticulum membrane',
    'COPI-coated vesicle membrane' : 'Vesicle membrane',    
    'Synaptic cell membrane': 'Eukaryotic plasma membrane',
    'Endosome membrane': 'Endosome membrane',
    'Postsynaptic density membrane': 'Eukaryotic plasma membrane',
    'Cilium membrane': 'Eukaryotic plasma membrane',
    'Microsome membrane': 'Endoplasmic reticulum membrane',
    'Chloroplast membrane': 'Chloroplast inner membrane',
    'Host endoplasmic reticulum membrane': 'Endoplasmic reticulum membrane',
    'Host mitochondrion': 'Mitochondrial inner membrane', 
    'Vacuole membrane': 'Vacuole membrane',
    'Cell outer membrane': "Bacterial Gram-negative outer membrane",
    'Host Golgi apparatus membrane': 'Golgi membrane',
    'Early endosome membrane': 'Endosome membrane',
    'Early endosome': 'Endosome membrane',
    'Ruffle': 'Eukaryotic plasma membrane',
    'Cytoplasmic vesicle membrane': 'Vesicle membrane',
    'Golgi apparatus': 'Golgi membrane',
    'Dendritic spine membrane': 'Eukaryotic plasma membrane',
    'Host nucleus membrane': 'Nuclear inner membrane',
    'Host rough endoplasmic reticulum membrane': 'Endoplasmic reticulum membrane',
    'Host mitochondrion outer membrane': 'Mitochondrial outer membrane',
    'Late endosome': 'Endosome membrane',
    'Lysosome': 'Lysosome membrane', 
    'Host endosome': 'Endosome membrane',
    'Host lysosome': 'Lysosome membrane',
    'Recycling endosome membrane': 'Endosome membrane',
    'Recycling endosome': 'Endosome membrane',
    'Vesicle': 'Vesicle membrane',
    'Golgi stack membrane': 'Golgi membrane',
    'Cell tip': 'Eukaryotic plasma membrane',
    'COPII-coated vesicle membrane': 'Vesicle membrane',
    'Secretory vesicle membrane': 'Vesicle membrane',
    'Multivesicular body membrane': 'Endosome membrane',
    'Basal cell membrane': 'Eukaryotic plasma membrane',
    'Phagosome': 'Vesicle membrane',
    'Microvillus membrane': 'Eukaryotic plasma membrane',
    'Peroxisome membrane': 'Peroxisome membrane',
    'Chloroplast thylakoid lumen': 'Thylakoid membrane', # we have already established that it's in the membrane. ok.
    'Target cell membrane': 'Secreted', # this is different from the viral "host" - this is bacterial toxins.
    'Secreted': 'Secreted',
}

ignore_locations = [
    "Bacterial flagellum basal body",
    "Membrane raft",
    'Melanosome',
    'Clathrin-coated pit', 
    'Growth cone', 
    'Focal adhesion',
    'Lamellipodium membrane', 
    'Cytoplasm', # could be too many things
    'Host cell membrane', # need to manually check if host is bacteria or eukaryote
    'Host cytoplasm', 
    'Host apical cell membrane',
    'Axon',
    'Perikaryon',
    'Perinuclear region',
    'Dendrite',
    'Dendritic spine',
    'Synapse',
    'Cytosol', # could be too many things
    'Nucleus', # ambiguous
    'Gap junction',
    'Cell surface',
    'Sarcomere',
    'Z line',
    'Host lipid droplet',
    'Host nucleus',
    'Host perinuclear region',
    'Lipid droplet',
    'Autophagosome',
    'Autophagosome membrane',
    'Stereocilium membrane',
    'Stereocilium',
    'Tight junction',
    'Cell cortex',
    'Melanosome membrane', # don't model this
    'Cell junction',
    'Microneme membrane',
    'Presynapse',
    'Extracellular exosome',
    'Cell projection',
    'Photoreceptor inner segment',
    'Photoreceptor outer segment',
    'Bud',
    'Cell septum',
    'Postsynaptic density',
    'Presynaptic cell membrane',
    'Cilium',
    'Cytoskeleton',
    'Photoreceptor inner segment membrane',
    'Photoreceptor outer segment membrane',
    'Phagocytic cup',
    'Phagosome membrane',
    'Synaptosome',
    'Cilium basal body',
    'Host membrane',
    'Host mitochondrion membrane',
    'Periplasm',
    'Inflammasome',
    'Cell envelope',
    'Etioplast membrane', # can't tell inner or outer.
    'Host endosome membrane', # ambiguous in the cases we see
]



df = df.set_index(['Entry'])
# drop "Membrane" - useless.
df = df[df['location'] != 'Membrane']

# we define a hierarchy of evidence codes. experimental is best.
# so that we can iterate all annotations and in case they map to the same location, we keep the highest evidence code.
evidence_code_levels = {
    'ECO_0000269': 2,
    'ECO_0000305': 2, # curator inference based on article
    'ECO_0000303': 1, # statements in published article without further reference 
    'ECO_0000255': 1, # manual assertion
    'ECO_0000256': 1, # automatic assertion
    'ECO_0000250': 1, # sequence similarity
}

# these are cases where OPM clashes with Uniprot. Each was manually reviewed.
# if it's in here, we ignore OPM and add the indicated locations.
opm_overrides = {
    'A0A0F6AK20': ['Bacterial Gram-positive plasma membrane'],
    'A0A1L3MZ94': ['Eukaryotic plasma membrane'],
    'A0A4X1T6M0': ['Mitochondrial inner membrane'], # NADH dehydrogenase
    'A0A4X1VPG4': ['Mitochondrial inner membrane'], # NADH dehydrogenase
    'A0A836CQA7': ['Mitochondrial inner membrane'], # NADH dehydrogenase
    'A0PK00': ['Nucleus outer membrane', 'Nuclear inner membrane'], # UP says inner, OPM says outer, paper just says nuclear.
    'Q8C1E7': ['Nuclear inner membrane'], # UP says inner, OPM says outer.
    'E5Q323': ['Mitochondrial inner membrane'], # OPM is right.
    'F2QVG4': ['Endoplasmic reticulum membrane', 'Eukaryotic plasma membrane'], # ER membrane call is based on interpro family.
    'P03898': ['Mitochondrial inner membrane'], # respiratory chain complex I
    'P0A312': ['Gram-positive plasma membrane'], # bacteriocin kills lactococci.
    'P50637': ['Mitochondrial outer membrane'], # OPM is right.
    'P56632': ['Mitochondrial inner membrane'], # OPM wrong.
    'Q02380': ['Mitochondrial inner membrane'], # OPM wrong.
    'Q8HXG5': ['Mitochondrial inner membrane'], # OPM wrong.
    'Q6P5S7': ['Lysosome membrane'], # human, opm has vacuole, UP endomembrane system
    'A5A616': ['Gram-negative outer membrane'], # OPM has gram pos for e coli.
    'G0GAP6': ['Gram-negative outer membrane'], # OPM has euk for bacterium
    'O75787': ['Lyosome membrane'], # human, OPM has vacuole
    'P0C5R9': ['Golgi membrane'], # OPM right.
    'P23956': ['Lysosome membrane'], # bos, OPM has vacuole
    'P40682': ['Lysosome membrane'], # bos, OPM has vacuole
    'Q15904': ['Lysosome membrane'], # human, OPM has vacuole
    'Q99437': ['Lysosome membrane'], # human, OPM has vacuole
    'P41806': ['Vacuole membrane'], # OPM right
    'P42838': ['Eukaryotic plasma membrane'], # OPM no evidence in paper
    'Q03395': ['Eukaryotic plasma membrane'],
    'Q2TA24': ['Vesicle membrane'], # OPM no evidence in paper
    'Q3E7B6': ['Vacuole membrane'], # nothing in UP.
    'Q8N766': ['Endoplasmic reticulum membrane'], # ER already in name, not sure where OPM info is coming from.
    'Q9P0I2': ['Endoplasmic reticulum membrane'], # ER already in name, not sure where OPM info is coming from.
    'Q92542': ['Vesicle membrane'], # OPM no evidence in paper
    'Q99MB1': ['Endoplasmic reticulum membrane'], # Ancient UP entry before evidence codes.
    'Q9NV96': ['Endoplasmic reticulum membrane'], # Nothing in UP.
    'P35670': ['Goigi membrane', 'Endosome membrane', 'Vesicle membrane'], # OPM no evidence in paper, vesicles mentioned.
    'P23942': ['Eukaryotic plasma membrane'], # uniport has weird photoreceptor locations only

    'P01375':  ['Eukaryotic plasma membrane'], # ignore uniprot secreted, belongs to other isoform
    'P05067': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'P10912': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'P14753': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'P19235': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'P35968': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'Q07699': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'Q09328': ['Golgi membrane'], # ignore secreted soluble form
    'Q5T601': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'Q99PJ1': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'Q9BYF1': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'Q9NZC2': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'Q9UBS5': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'Q9Y653': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'Q9NZQ7': ['Eukaryotic plasma membrane'], # ignore secreted soluble form
    'P19438': ['Eukaryotic plasma membrane'], # ignore secreted soluble form

    # virus proteins. we check that the host is indeed eukaryotic and use what is in uniprot and opm.
    'A0A0P0CE34': ['Viral membrane', 'Eukaryotic plasma membrane'],
    'A0A0P0CE34': ['Viral membrane', 'Eukaryotic plasma membrane'],
    'A0A0P0BWJ4': ['Viral membrane', 'Eukaryotic plasma membrane'],
    'Q88628': ['Viral membrane', 'Eukaryotic plasma membrane'],
    'Q9WLK8': ['Viral membrane', 'Endoplasmic reticulum membrane'],
    'P03086': ['Viral membrane', 'Eukaryotic plasma membrane', 'Endoplasmic reticulum membrane'],
    'P03208': ['Eukaryotic plasma membrane', 'Mitochondrial inner membrane'],
    'P0DTC3': ['Viral membrane', 'Eukaryotic plasma membrane', 'Endoplasmic reticulum membrane', 'Endosome membrane', 'Lysosome membrane'],
    'P59637': ['Viral membrane', 'Golgi membrane'],
    'A0A0P0CE34': ['Viral membrane'],
    'O92972': ['Endoplasmic reticulum membrane', 'Eukaryotic plasma membrane', 'Mitochondrial inner membrane', 'Viral membrane'],
    'O39928': ['Endoplasmic reticulum membrane', 'Eukaryotic plasma membrane', 'Mitochondrial inner membrane', 'Viral membrane'],

    'P69333': ['Euakryotic plasma membrane'],
    'P0DTC4': ['Golgi membrane'], # opm no evidence in paper
    'P0DTC5': ['Golgi membrane'], # opm no evidence in paper
    'P25106': ['Endosome membrane', 'Eukaryotic plasma membrane'], # endosome in favor of OPM vesicle.
    'P27449': ['Lysosome membrane'], # human, OPM has vacuole
    'P81134': ['Lysosome membrane'], # bos, OPM has vacuole
    'Q2KIB5': ['Lysosome membrane'], # bos, OPM has vacuole

    # gram pos in our scheme.
    'Q9WYC4': ['Bacterial Gram-positive plasma membrane'],
    'Q9X1G6': ['Bacterial Gram-positive plasma membrane'],
    'Q9X1H2': ['Bacterial Gram-positive plasma membrane'],
    'Q9X1B7': ['Bacterial Gram-positive plasma membrane'],
    'P9WN03': ['Bacterial Gram-positive plasma membrane'],
    'Q9WZ31': ['Bacterial Gram-positive plasma membrane'],

    # chromaphore
    'P10717': ['Thylakoid membrane'],
    'A0A2S6NEP5': ['Thylakoid membrane'],
    'Q6N9L4': ['Thylakoid membrane'], # light harvesting system, uniprot auto annotations only.
    'Q6N9L5': ['Thylakoid membrane'], # light harvesting system, uniprot auto annotations only.
    'Q7M119': ['Thylakoid membrane'], # light harvesting system, uniprot auto annotations only.
    'Q7M158': ['Thylakoid membrane'], # light harvesting system, uniprot auto annotations only.
    'Q8DJ02': ['Thylakoid membrane'], # manually curated.
    'Q8DKY0': ['Thylakoid membrane'], # rule, cyanobacteria.
    'Q8DL29': ['Thylakoid membrane'], # rule, cyanobacteria.
    'Q8DL32': ['Thylakoid membrane'], # rule, cyanobacteria.

    # uniprot says chloroplast, OPM thylakoid --> Photosystem I, so we go with OPM.
    'Q9FG89:': ['Thylakoid membrane'], # OPM has thylakoid, uniprot chloroplast, but is photosystem I.
    'Q9S7N7': ['Thylakoid membrane'], # OPM has thylakoid, uniprot chloroplast, but is photosystem I.

    # betas with generic membrane in uniprot
    'P0AEA2': ['Bacterial Gram-negative outer membrane'],
    'Q51006': ['Bacterial Gram-negative outer membrane'],
    'Q8RTE3': ['Bacterial Gram-negative outer membrane'],

    'P13423': ['Secreted'], # B anthracis toxin, host endosome
    'Q48152': ['Bacterial Gram-negative outer membrane'], # autotransporter, UP missed membrane annot
    'E6MVD9': ['Bacterial Gram-negative outer membrane'], # autotransporter, ignore secreted
    'Q45340': ['Bacterial Gram-negative outer membrane'], # autotransporter, ignore secreted

    'Q5Y4Y6': ['Eukaryotic plasma membrane'], # Eukaryotic gasdermin, activated in cytosol by cleavage, no secretion
    'Q8TAX9': ['Eukaryotic plasma membrane'], # Eukaryotic gasdermin, activated in cytosol by cleavage, no secretion
    
}

# clashes where uniprot is less accurate than OPM.
uniprot_wrong = [
    'Q9FG89',
    'Q9S7N7', # photosystem I, chloroplast, but OPM has thylakoid.
]

all_labels = []
for h in tqdm(headers):
    protein_id = h.split('|')[0][1:]

    opm_location = h.split('|')[3].split(':')[1]

    default_dict = {
        "Archaebacterial membrane": 0,
        "Bacterial Gram-negative inner membrane": 0,
        "Bacterial Gram-negative outer membrane": 0,
        "Eukaryotic plasma membrane": 0,
        "Mitochondrial inner membrane": 0,
        "Endoplasmic reticulum membrane": 0,
        "Thylakoid membrane": 0,
        "Bacterial Gram-positive plasma membrane": 0,
        "Golgi membrane": 0,
        "Nuclear inner membrane": 0,
        "Peroxisome membrane": 0,
        "Endosome membrane": 0,
        "Vacuole membrane": 0,
        "Vesicle membrane": 0,
        "Viral membrane": 0,
        "Chloroplast inner membrane": 0,
        "Chloroplast outer membrane": 0,
        "Mitochondrial outer membrane": 0,
        "Lysosome membrane": 0,
        "Nucleus outer membrane": 0,
        "Cytoplasmic granule membrane": 0,
        'Secreted': 0,
    }



    if protein_id in df.index and protein_id not in uniprot_wrong:
        prot_annot_df = df.loc[[protein_id]]
        for _, row in prot_annot_df.iterrows():
            # some locations are just not helpful
            if row["location"] in ignore_locations:
                continue
            
            code = evidence_code_levels[row['evidence_code']]
            # add all the locations to the default dict
            location = row['location']
            if location in LOCATION_MAP:
                default_dict[LOCATION_MAP[location]] = max(default_dict[LOCATION_MAP[location]], code)
            elif location in ['Cell inner membrane', 'Cell membrane']:
                if row['group'] == 'Gram-positive':
                    default_dict['Bacterial Gram-positive plasma membrane'] = max(default_dict['Bacterial Gram-positive plasma membrane'], code)
                elif row['group'] == 'Gram-negative':
                    default_dict['Bacterial Gram-negative inner membrane'] = max(default_dict['Bacterial Gram-negative inner membrane'], code)
                elif row['group'] == 'Archaea':
                    default_dict['Archaebacterial membrane'] = max(default_dict['Archaebacterial membrane'], code)
                elif row['group'] == 'Eukarya':
                    default_dict['Eukaryotic plasma membrane'] = max(default_dict['Eukaryotic plasma membrane'], code)
                else:
                    print(f"Unknown group for {protein_id}: {row['group']}")
                    # if it is in opm_overrides, we have handled it (e.g. virus proteins)
                    if protein_id not in opm_overrides:
                        import ipdb; ipdb.set_trace()
                    # import ipdb; ipdb.set_trace()        

            elif location == 'Endomembrane system':
                #The main components of the endomembrane system are endoplasmic reticulum, 
                # Golgi apparatus, vesicles and cell membrane and nuclear envelope.
                default_dict['Endoplasmic reticulum membrane'] = max(default_dict['Endoplasmic reticulum membrane'], code)
                default_dict['Golgi membrane'] = max(default_dict['Golgi membrane'], code)
                default_dict['Vesicle membrane'] = max(default_dict['Vesicle membrane'], code)
                default_dict['Eukaryotic plasma membrane'] = max(default_dict['Eukaryotic plasma membrane'], code)
                default_dict['Nuclear inner membrane'] = max(default_dict['Nuclear inner membrane'], code)
            elif location == 'Endoplasmic reticulum-Golgi intermediate compartment membrane':
                default_dict['Endoplasmic reticulum membrane'] = max(default_dict['Endoplasmic reticulum membrane'], code)
                default_dict['Golgi membrane'] = max(default_dict['Golgi membrane'], code)
                default_dict['Vesicle membrane'] = max(default_dict['Vesicle membrane'], code)
            elif location == 'Host endoplasmic reticulum-Golgi intermediate compartment':
                default_dict['Endoplasmic reticulum membrane'] = max(default_dict['Endoplasmic reticulum membrane'], code)
                default_dict['Golgi membrane'] = max(default_dict['Golgi membrane'], code)
                default_dict['Vesicle membrane'] = max(default_dict['Vesicle membrane'], code)


            else:
                print(f"Unknown location for {protein_id}: {location}")
                import ipdb; ipdb.set_trace()

        # check for conflict with OPM label and report
        if opm_location in default_dict:
            if default_dict[opm_location] > 0:
                # evidence gets upped to 2 if uniprot agrees with OPM on some level - we keep the annotation.
                default_dict[opm_location] = evidence_code_levels['ECO_0000269']
            elif protein_id in opm_overrides:
                for loc in opm_overrides[protein_id]:
                    default_dict[loc] = evidence_code_levels['ECO_0000269']
            else:
                print(f"Conflict with OPM label for {protein_id}: {opm_location}")
                import ipdb; ipdb.set_trace()
        else:
            print(f"Conflict with OPM label for {protein_id}: {opm_location}")

    # case where we don't have uniprot info, or ignore it.
    else:
        print('No uniprot info for', protein_id)
        default_dict[opm_location] = evidence_code_levels['ECO_0000269']


        # check for no labels and report
        if sum(default_dict.values()) == 0:
            print(f"No labels for {protein_id}")

    all_labels.append(default_dict)

df = pd.DataFrame(all_labels, columns=default_dict.keys())
df.index = [h.split('|')[0][1:] for h in headers]
# require evidence level 2.
df = (df>1).astype(int)



memtype_to_int = {
        "Archaebacterial membrane": 1,
        "Bacterial Gram-negative inner membrane": 2,
        "Bacterial Gram-negative outer membrane": 3,
        "Eukaryotic plasma membrane": 4,
        "Mitochondrial inner membrane": 5,
        "Endoplasmic reticulum membrane": 6,
        "Thylakoid membrane": 7,
        "Bacterial Gram-positive plasma membrane": 8,
        "Golgi membrane": 9,
        "Nuclear inner membrane": 10,
        "Peroxisome membrane": 11,
        "Endosome membrane": 12,
        "Vacuole membrane": 13,
        "Vesicle membrane": 14,
        "Viral membrane": 15,
        "Chloroplast inner membrane": 16,
        "Chloroplast outer membrane": 17,
        "Mitochondrial outer membrane": 18,
        'Secreted': 20,
        "Lysosome membrane": 21,
        "Nucleus outer membrane": 22,
        "Cytoplasmic granule membrane": 24,
}

json_out_dict = {}
for idx, row in df.iterrows():
    true_labels = row[row == 1].index.tolist()
    true_labels = [str(memtype_to_int[l]) for l in true_labels] # string encode, as fasta file labels are also strings.
    json_out_dict[idx] = true_labels

with open('memtype_labels_for_experimental.json', 'w') as f:
    json.dump(json_out_dict, f, indent=4)
