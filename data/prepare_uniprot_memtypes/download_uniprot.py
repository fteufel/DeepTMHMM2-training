"""
This script submits SPARQL queries to Uniprot,
retrieves the sequences, homology reduces them against the experimental datasets,
and saves them with the annotated membrane types.
"""

import pandas as pd
import os
import subprocess
import shutil
import tempfile
from io import StringIO
from SPARQLWrapper import SPARQLWrapper, CSV
from hashlib import md5
import json

RERUN_SPARQL = False # wether to rerun SPARQL queries or access cache if available
FILTER_FILES = ['../split/alpha_for_graphpart.fasta', '../split/beta_for_graphpart.fasta']

def mmseqs2_homology_reduce_a_to_b(entity_a_fp: str, entity_b_fp: str, threshold: float = 0.3, seq_id_mode: int = 0):
    '''Identify sequences in set A that have above-threshold matches in set B and remove them.'''

    out_file = 'search_result.txt'
    temp_path = 'mmseqs_temp'
    os.makedirs(temp_path, exist_ok=True)
    
    subprocess.run(['mmseqs', 'easy-search', entity_a_fp, entity_b_fp, out_file, temp_path, '--seq-id-mode', str(seq_id_mode), '--format-mode', '4', '-s', '7.5'], stdout=subprocess.DEVNULL)
    shutil.rmtree(temp_path)

    df = pd.read_csv(out_file, sep='\t')

    df = df.sort_values('fident', ascending=False).drop_duplicates('query', keep='first')
    df = df.loc[df['fident']>threshold]

    os.remove(out_file)

    return df['query'].tolist()

def reduce_to_experimental(df, experimental_fastas, threshold=0.3):
    '''Reduce the uniprot dataset to the experimental data.'''

    df = df.copy()

    with tempfile.TemporaryDirectory() as temp_dir:
        with open(os.path.join(temp_dir, 'uniprot.fasta'), 'w') as f:
            for index, row in df.iterrows():
                f.write(f'>{row["Entry"]}\n{row["Sequence"]}\n')

        up_to_remove = []
        for fasta in experimental_fastas:
            up_to_remove += mmseqs2_homology_reduce_a_to_b(os.path.join(temp_dir, 'uniprot.fasta'), fasta, threshold)

        up_to_remove = set(up_to_remove)
        df = df[~df['Entry'].isin(up_to_remove)]

    return df

sparql = SPARQLWrapper("https://sparql.uniprot.org/sparql")
sparql.setReturnFormat(CSV)
all_dfs = []

# 1	Archaebacterial membrane|cytoplasmic/extracellular
# query = "(cc_scl_term_exp:SL-0039) AND (ft_transmem:*) AND (taxonomy_id:2157)"

query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/39>)) # cell membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2157 . #Archaea
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
# hash the query to ensure data matches the query.
h = md5(query.encode()).hexdigest()

if RERUN_SPARQL or not os.path.exists(f'raw/1_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/1_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/1_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, ['../split/alpha_for_graphpart.fasta', '../split/beta_for_graphpart.fasta'], threshold=0.2)
df['memtype_label'] = 1

print(f'Archaeal membrane|cytoplasmic/extracellular: {len(df)} proteins after reduction from {count_before}')

all_dfs.append(df)


# 2	Bacterial Gram-negative inner membrane|cytoplasmic/periplasm
# query = '(cc_scl_term_exp:SL-0039) AND (ft_transmem:*) AND (taxonomy_id:2)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>

SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence code we want (experimental)
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/39>)) # cell membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2 . # Bacteria
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # get rid of gram positives.
  MINUS {
    ?organism rdfs:subClassOf taxon:1239 . # Bacillota # but  taxon:53433	and taxon: 909932 would be ok - even though they are also in taxon:1239
    FILTER NOT EXISTS { ?organism rdfs:subClassOf taxon:53433 . } # exception Halanaerobiales
    FILTER NOT EXISTS { ?organism rdfs:subClassOf taxon:909932 . } # exception Negativicutes	
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:201174 . # Actinomycetota
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:200918 . # Thermotogota
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:200795 . # Chloroflexota
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:95818 . # Candidatus Saccharibacteria
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:544448 . # Mycoplasmatota
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
# hash the query to ensure data matches the query.
h = md5(query.encode()).hexdigest()

if RERUN_SPARQL or not os.path.exists(f'raw/2_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/2_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/2_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 2

print(f'Bacterial Gram-negative inner membrane|cytoplasmic/periplasm: {len(df)} proteins after reduction from {count_before}')

all_dfs.append(df)

# 8	Bacterial Gram-positive plasma membrane|cytoplasmic/periplasm 718
query ="""
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>

SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence code we want (experimental)
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/39>)) # cell membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2 .
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # filter to gram positive only
  {
    ?organism rdfs:subClassOf taxon:1239 . # Bacillota
    FILTER EXISTS { ?organism rdfs:subClassOf taxon:53433 . } # exception
    FILTER EXISTS { ?organism rdfs:subClassOf taxon:909932 . } # exception
  }
  UNION {
    ?organism rdfs:subClassOf taxon:201174 . # Actinomycetota
  }
  UNION {
    ?organism rdfs:subClassOf taxon:200918 . # Thermotogota
  }
  UNION {
    ?organism rdfs:subClassOf taxon:200795 . # Chloroflexota
  }
  UNION {
    ?organism rdfs:subClassOf taxon:95818 . # Candidatus Saccharibacteria
  }
  UNION {
    ?organism rdfs:subClassOf taxon:544448 . # Mycoplasmatota
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/8_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']
    df.to_csv(f'raw/8_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/8_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 8

print(f'Bacterial Gram-positive plasma membrane|cytoplasmic/periplasm: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)

# 3	Bacterial Gram-negative outer membrane|periplasm/extracellular
# query = '(cc_scl_term_exp:SL-0040) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>

SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence code we want (experimental)
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/40>)) # outer membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2 . # Bacteria
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # get rid of gram positives.
  MINUS {
    ?organism rdfs:subClassOf taxon:1239 . # Bacillota # but  taxon:53433	and taxon: 909932 would be ok - even though they are also in taxon:1239
    FILTER NOT EXISTS { ?organism rdfs:subClassOf taxon:53433 . } # exception Halanaerobiales
    FILTER NOT EXISTS { ?organism rdfs:subClassOf taxon:909932 . } # exception Negativicutes	
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:201174 . # Actinomycetota
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:200918 . # Thermotogota
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:200795 . # Chloroflexota
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:95818 . # Candidatus Saccharibacteria
  }
  MINUS {
    ?organism rdfs:subClassOf taxon:544448 . # Mycoplasmatota
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/3_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']
    df.to_csv(f'raw/3_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/3_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 3

print(f'Bacterial Gram-negative outer membrane|periplasm/extracellular: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)


# 4	Eukaryotic plasma membrane	cytoplasmic side	extracellular side
# query = '(cc_scl_term_exp:SL-0039) AND (ft_transmem:*) AND (taxonomy_id:2759)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/39>)) # cell membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/4_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']
    df.to_csv(f'raw/4_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/4_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 4

print(f'Eukaryotic plasma membrane|cytoplasmic side|extracellular side: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)

# 5	Mitochondrial inner membrane	mitochondrial matrix	intermembrane space 
# query = '(cc_scl_term_exp:SL-0168) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/168>)) # mitochondrion inner membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/5_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']
    df.to_csv(f'raw/5_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/5_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 5

print(f'Mitochondrial inner membrane|mitochondrial matrix|intermembrane space: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)

# 6	Endoplasmic reticulum membrane	cytoplasmic side	lumenal side 
# query = '(cc_scl_term_exp:SL-0097) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/97>)) # Endoplasmic reticulum membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/6_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']
    df.to_csv(f'raw/6_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/6_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 6

print(f'Endoplasmic reticulum membrane|cytoplasmic side|lumenal side: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)


# 7	Thylakoid membrane	stroma	thylakoid space SL-0058
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/58>)) # Thylakoid membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/7_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/7_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/7_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 7

print(f'Thylakoid membrane|stroma|thylakoid space: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)

# cyanobacteria would be these: (cc_scl_term_exp:SL-0045) AND (ft_transmem:*)

# 9	Golgi membrane	cytoplasmic side	lumenal side
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/134>)) # Golgi apparatus membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/9_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/9_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/9_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 9

print(f'Golgi membrane|cytoplasmic side|lumenal side: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)


# 10	Nuclear inner membrane	nucleus matrix side	intermembrane space
# query = '(cc_scl_term_exp:SL-0179) AND (ft_transmem:*)' #NOTE low and mixes with ER.
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/179>)) # Nucleus inner membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/10_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/10_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/10_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 10

print(f'Nuclear inner membrane|nucleus matrix side|intermembrane space: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)



# 11	Peroxisome membrane	cytoplasmic side	lumenal side
# query = '(cc_scl_term_exp:SL-0203) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/203>)) # Peroxisome membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/11_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/11_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/11_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 11

print(f'Peroxisome membrane|cytoplasmic side|lumenal side: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)




# 12	Endosome membrane	cytoplasmic side	lumenal side
# query = '(cc_scl_term_exp:SL-0100) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/100>)) # Endosome membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()

if RERUN_SPARQL or not os.path.exists(f'raw/12_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/12_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/12_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 12

print(f'Endosome membrane|cytoplasmic side|lumenal side: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)

# 13	Vacuole membrane	cytoplasmic side	lumenal side
# query = '(cc_scl_term_exp:SL-0271) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/271>)) # Vacuole membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/13_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/13_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/13_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 13

print(f'Vacuole membrane|cytoplasmic side|lumenal side: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)


# 14	Vesicle membrane	cytoplasmic side	lumenal side
# SL-0089
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/89>)) # Vesicle membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/14_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/14_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/14_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 14

print(f'Vesicle membrane|cytoplasmic side|lumenal side: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)

# 15	Viral membrane	intravirion side	virion surface
# 0275
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/275>)) # Virion membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:10239 . #Virus
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/15_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/15_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/15_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 15

print(f'Viral membrane|intravirion side|virion surface: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)


# 16	Chloroplast inner membrane	stroma	intermembrane space
# query = '(cc_scl_term_exp:SL-0051) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/51>)) # Chloroplast inner membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/16_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/16_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/16_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 16

print(f'Chloroplast inner membrane|stroma|intermembrane space: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)

# 17	Chloroplast outer membrane	cytoplasmic side	intermembrane space
# query = '(cc_scl_term_exp:SL-0054) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/54>)) # Chloroplast outer membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()

if RERUN_SPARQL or not os.path.exists(f'raw/17_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/17_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/17_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 17

print(f'Chloroplast outer membrane|cytoplasmic side|intermembrane space: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)


# 18	Mitochondrial outer membrane	cytoplasmic side 	intermembrane space
# query = '(cc_scl_term_exp:SL-0172) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/172>)) # Mitochondrial outer membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/18_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/18_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/18_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 18

print(f'Mitochondrial outer membrane|cytoplasmic side|intermembrane space: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)



# 21	Lysosome membrane	cytoplasmic side	lumenal side
# query = '(cc_scl_term_exp:SL-0157) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/157>)) # Lysosome membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/21_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/21_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/21_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 21

print(f'Lysosome membrane|cytoplasmic side|lumenal side: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)

# 22	Nucleus outer membrane	cytoplasmic side	intermembrane space
# query = '(cc_scl_term_exp:SL-0183) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/183>)) # Nucleus outer membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/22_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/22_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/22_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 22

print(f'Nucleus outer membrane|cytoplasmic side|intermembrane space: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)

# 24	Cytoplasmic granule membrane	cytoplasmic side	intermembrane space
# query = '(cc_scl_term_exp:SL-0282) AND (ft_transmem:*)'
query = """
PREFIX up: <http://purl.uniprot.org/core/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>


SELECT DISTINCT ?protein ?componentLabelPrefLabel ?evidence ?sequenceValue
WHERE 
{
  {
    # select proteins that have the subcellular locations we want and the evidence codes we want
    SELECT ?protein ?location ?componentLabel ?componentLabelPrefLabel ?attribution ?evidence WHERE {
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
      FILTER (?componentLabel IN (
          <http://purl.uniprot.org/locations/282>)) # Cytoplasmic granule membrane
      FILTER (?evidence IN (
          <http://purl.obolibrary.org/obo/ECO_0000269>, 
          <http://purl.obolibrary.org/obo/ECO_0000303>, 
          <http://purl.obolibrary.org/obo/ECO_0000305>,
          <http://purl.obolibrary.org/obo/ECO_0000250>))
    }
  }
  ?protein up:sequence ?sequence .
  ?protein up:organism ?organism .
  ?organism rdfs:subClassOf taxon:2759 . #Eukarya
  ?sequence rdf:value ?sequenceValue .
  MINUS {
    # remove fragments
    ?sequence up:fragment ?fragment .
  }
  # conditions to check for TM - either a an annotation, or as a location.
  # no evidence level is required for these things.
  FILTER EXISTS {
    { ?protein up:annotation ?tm_annot .
    ?tm_annot rdf:type ?annotationType .
    FILTER (?annotationType = up:Transmembrane_Annotation) }
  UNION
    { ?protein up:annotation ?location .
      ?location a up:Subcellular_Location_Annotation .
      ?location up:locatedIn ?component .
      FILTER (?component IN (
          <http://purl.uniprot.org/locations/9905>, # additional locations
          <http://purl.uniprot.org/locations/9906>,
          <http://purl.uniprot.org/locations/9907>,
          <http://purl.uniprot.org/locations/9908>,
          <http://purl.uniprot.org/locations/9909>)) }
    }
}
"""
h = md5(query.encode()).hexdigest()
if RERUN_SPARQL or not os.path.exists(f'raw/24_{h}.csv'):
    sparql.setQuery(query)
    results = sparql.query().convert()
    df = pd.read_csv(StringIO(results.decode('utf-8')))
    df['Entry'] = df['protein'].str.split('/').str[-1]
    df['Sequence'] = df[' sequenceValue']

    df.to_csv(f'raw/24_{h}.csv', index=False)
else:
    df = pd.read_csv(f'raw/24_{h}.csv')

df = df.drop_duplicates('Entry', keep='first')
count_before = len(df)
df = reduce_to_experimental(df, FILTER_FILES, threshold=0.2)
df['memtype_label'] = 24

print(f'Cytoplasmic granule membrane|cytoplasmic side|intermembrane space: {len(df)} proteins after reduction from {count_before}')
all_dfs.append(df)


df = pd.concat(all_dfs)
df['memtype_label_str'] = df['memtype_label'].astype(str)
multilabel_memtypes = df.groupby('Entry')['memtype_label_str'].apply(list).to_dict()

with open('uniprot_membrane_proteins_multilabel.json', 'w') as f:
    json.dump({
        'labels': multilabel_memtypes,
        'sequences': df.drop_duplicates('Entry', keep='first').set_index('Entry')['Sequence'].to_dict()
    }, f, indent=4)




# write single-label data to fasta file
df = df.drop_duplicates('Entry', keep=False)

with open('uniprot_membrane_proteins.fasta', 'w') as f:
    for i, row in df.iterrows():
        f.write(f'>{row["Entry"]}|{row["memtype_label"]}\n{row["Sequence"]}\n')
