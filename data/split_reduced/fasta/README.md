# Datasets

Topology data in 3-line fasta format:
```
>header
sequence
topology
```

Where topology is a string of the same length as the sequence, with the following characters:
- `M`: Transmembrane alpha helical segment
- `B`: Transmembrane beta strand segment
- `I`: Inside
- `O`: Outside
- `S`: Signal peptide
- `>`: Transit peptide
- `R`: Re-entrant region
- `F`: Interfacial region.
- `U`: Unknown (general case)
- `u`: Unknown (restricted case, no M/B/SP/TP allowed)
- `.`: Unknown (restricted case, no M/B allowed)

Note that the alpha and beta sets use membrane typed letters for the two sides of the membrane. These correspond to OPM and are not used by the topology model, as membrane type prediction i handled separately from the topology state space. See `side_label_mapping` in the config for how these are mapped to sides `a` and `b`.