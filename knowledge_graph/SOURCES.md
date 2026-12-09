# Sources for the MaizeReasoner knowledge graph

The `publications.tsv` file in the example snapshot lists the source articles for the literature graph. Each row contains the internal article ID, title, DOI where available, journal, year and access link. Use this link to consult the original publication and figures.

The table identifies the sources recorded in the molecular reference layer. Registry labels correspond to the values in `molecular_record.attributes.source_databases` and `family.namespace`. Some annotations reach the graph through another database. For example, TIGR accessions also occur within NCBIfam. The source names below identify provenance. Reuse of third-party materials is governed by the applicable upstream terms.

| Database | Labels in the graph |
| --- | --- |
| [Ensembl Plants](https://plants.ensembl.org/) | `Ensembl_Plants` |
| [GRASSIUS](https://grassius.org/) | `GRASSIUS`, `GRASSIUS_V5` |
| [MaizeGDB](https://www.maizegdb.org/) and [FETA](https://feta.maizegdb.org/data-sources) | `MaizeGDB`, `MaizeGDB_UniProt`, `MaizeGDB_FETA` |
| [NCBI Gene](https://www.ncbi.nlm.nih.gov/gene/) | `NCBI_Gene` |
| [PlantTFDB](https://planttfdb.gao-lab.org/) | `PlantTFDB` |
| [UniProt](https://www.uniprot.org/) | `UniProt`, `MaizeGDB_UniProt`, `UniProt_PANTHER` |
| [TIGRFAMs](https://www.ncbi.nlm.nih.gov/Structure/cdd/docs/tigrfams.html) and [NCBIfam](https://www.ncbi.nlm.nih.gov/Structure/protfam/about.html) | `Ensembl_TIGRFAM15`, `NCBIfam` |
| [HAMAP](https://hamap.expasy.org/) | `HAMAP` |
| [InterPro](https://www.ebi.ac.uk/interpro/) and member resources Pfam, PRINTS and SFLD | `InterPro`, `Pfam`, `PRINTS`, `SFLD` |
| [Rfam](https://rfam.org/) | `NCBI_Rfam` |
| [PANTHER](https://www.pantherdb.org/) | `PANTHER`, `PANTHER19`, `UniProt_PANTHER` |
| [PIRSF](https://proteininformationresource.org/pirwww/dbinfo/pirsf.shtml) | `PIRSF` |

NCBI distributes TIGRFAMs data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Its [resource page](https://www.ncbi.nlm.nih.gov/Structure/cdd/docs/tigrfams.html) provides the source publications and licensing information. The project's software license applies to its original construction code.
