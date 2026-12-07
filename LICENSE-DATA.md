# Terms of the questions, the answers and their sources

The code in this folder is under the Apache License 2.0 (`LICENSE`). This file covers what is not code: the
questions, the recorded answers and the write-ups.

It is one reader's account of each source's published terms as they stood on 2026-12-04. It is not legal advice.
Where a source's own terms say something else, the source's terms govern. Every source was retrieved on 2026-11-13,
and no label here is newer than that.

## What was made for this eval

Released under the Creative Commons Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0,
https://creativecommons.org/licenses/by-sa/4.0/):

- the wording of every question and of its answers;
- the 422 generated questions (`confound`, `pseudorep`, `leakage`, `numeric`), which use no source at all;
- the choice of records and the rules that label them (`bench/biodecide/bd_build.py` states each rule);
- every recorded answer under `bench/results/biodecide/`, and the write-ups.

The share-alike term is there because two sources below carry it (ChEMBL and TRRUST), so the questions built from
them have to keep it. Credit it as "Hypothesary biology decision eval, 2026", with a link to where you got it.

## What belongs to others, and stays under their terms

| questions | from | its terms | what was taken, and what was done to it |
|---|---|---|---|
| `scifact` 240, `route` 160 | SciFact (Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020), https://github.com/allenai/scifact | claims CC BY 4.0; abstracts from S2ORC under ODC-By 1.0 | Claims, abstracts and the annotators' labels. Each question sets one claim against one abstract. A `route` question lists the title and first sentence of several abstracts under a claim, and in a quarter of them the abstract that holds the evidence is left out. |
| `healthver` 102 | HealthVer (Sarrouti et al., "Evidence-based Fact-Checking of Health-related Claims", Findings of EMNLP 2021), https://github.com/sarrouti/HealthVer | CC BY 4.0 | Claims, evidence passages and labels from the development split, one claim and one passage a question. |
| `essential` 120 | The core essential (CEGv2) and non-essential (NEGv1) gene lists distributed with BAGEL, https://github.com/hart-lab/bagel | MIT | Gene symbols and which list each is on. |
| `alias` 200 | NCBI Gene, `Homo_sapiens.gene_info`, https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/ | NCBI places no restrictions on the use or distribution of its data; a submitter may hold rights in what it submitted | Official symbols and their synonyms. A question asks whether two names are one gene. |
| `drugdir` 160 | ChEMBL drug mechanisms, through its web services, https://www.ebi.ac.uk/chembl/ | CC BY-SA 3.0 | Drug name, target name, the target's organism and the action type, for single-protein targets. A question asks whether the drug raises or lowers the target's activity. |
| `tfdir` 160 | TRRUST v2 (Han et al., Nucleic Acids Research 2018), https://www.grnpedia.org/trrust/ | CC BY-SA 4.0 | Transcription factor, target gene and the recorded mode of regulation, for pairs recorded one way only and from at least two papers. |
| `trial` 200 | ClinicalTrials.gov, through its API, https://clinicaltrials.gov | its terms and conditions, which ask anyone passing its records on to name the source, show the date, say what was changed and keep the data current | The trial's number and the label only. The record is not here: `rebuild.py` takes it from ClinicalTrials.gov. See the next section. |
| `pubmedqa` 160 | PubMedQA (Jin et al., EMNLP-IJCNLP 2019), https://github.com/pubmedqa/pubmedqa | MIT for its repository; the abstracts are their publishers' or authors' | The PMID and the annotators' label only. The abstract and the question are not here: `rebuild.py` takes them from PubMedQA's own file. |
| `pubmed_mesh` 320, `retract` 160 | PubMed, https://pubmed.ncbi.nlm.nih.gov | NLM claims no copyright in abstracts; publishers or authors may hold it | The PMID, and the label: the MeSH terms NLM's indexers gave the paper, or whether PubMed marks it retracted. For `retract`, also the journal's abbreviation and the year. The title and abstract are not here: `rebuild.py` takes them from PubMed. |

## ClinicalTrials.gov records

No ClinicalTrials.gov record is copied here. A dated copy could not be kept current, as its terms ask, so each of
the 200 questions carries only the trial's NCT number and its label: whether the record's overall status on
2026-11-13 was terminated or completed. The current record of any of them is at
`https://clinicaltrials.gov/study/<its NCT number>`.

`rebuild.py` fetches the 200 records and lays each out as the question used it, in eight labelled lines: the brief
title, the phase, the first six conditions, the first six interventions with their type, four design fields
(allocation, model, masking, purpose), the class of the lead sponsor without its name, the year the trial started,
and the brief summary cut to 1,200 characters. Case and spacing are changed in those fields and no word is. When the
eval was built, records with a summary under 120 characters, or whose title or summary gave the outcome away, were
not used. A record edited since then gives different lines, and the script says so.

Source of the data: ClinicalTrials.gov, a service of the U.S. National Library of Medicine. No right is claimed in
its records.

## PubMed and MEDLINE

The PMIDs, MeSH terms, publication types, journal abbreviations and years come from PubMed, courtesy of the U.S.
National Library of Medicine, as retrieved on 2026-11-13. NLM does not endorse this eval or anything said in it.
The titles and abstracts that 640 questions ask about are deliberately absent. `questions/items-withheld.jsonl`
holds a sha256 of each piece left out, which says whether a copy you fetch is the one the models were asked about.
