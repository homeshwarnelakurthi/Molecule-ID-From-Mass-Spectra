# Public code + discussion review (2026-11-15)

Sources: the discussion tab (threads 745715, 750330, 748270, 743254, 748068, 745029) and the top public notebooks.
The notebooks were downloaded to `research/public_nb/` (other people's code: read only, never commit). The decoded
"frozen 0.465" core is in the session scratchpad.

## 1. The visible test.parquet is a placeholder (thread 745715, data page)
- The visible test is a format example built from training spectra. The LB comes from a hidden rerun with different
  molecule_ids (staff confirmed). The hidden molecules are timsTOF, 157–1,159 Da, with 1–16 spectra each, "from
  biological extracts".
- So our "every test spectrum is an exact train copy" finding and our "test is drug-like, no COCONUT" finding are both
  about the placeholder only. v15 (= v12) is consistent with this.
- The v13a detector "shift" was measured on the placeholder. Its LB drop (−0.010) is still real, but is probably
  insertion noise or harm, not the shift we diagnosed.
- **Rule from now on:** never draw conclusions from the visible test file or the kernel's visible output.
- The public pipelines detect the rerun with an md5 of the test spectrum_ids. On the visible file they fill the
  answers with `CCO` to save time.

## 2. Allowed data (host answers, thread 748270)
- Allowed: train.parquet and models trained on it, MassSpecGym and models trained on it (ICEBERG/GLACIER MassSpecGym
  checkpoints are allowed, so we are OK), DreaMS, ChEBI/LIPID MAPS, CFM-ID 4, newer GNPS/MassBank/MoNA,
  GNPS-NIST14-MATCHES, the Enveda-180 Zenodo release, PubChem, COCONUT.
- CC BY-NC data is now allowed (thread 750330). NIST and anything derived from it is banned.

## 3. Why the public notebooks score 0.48–0.49 and we score 0.366
They all run one shared "frozen 0.465" pipeline (Gluzdov / Özer / prvsiyan) plus small overlays. The levers that
matter, by the authors' own measurements:

1. **Rank 1 is where the score is won or lost.** Learned rerankers that move rank 1 lose 0.02–0.4 on the LB, e.g. a
   neural rank-1 weight of 0.5 scored 0.448 and 1.0 scored 0.359, against 0.477 at 0.25. A reranker trained on
   Enveda-180 scored 0.08–0.17. They use leader-safe fusion: rank 1 from `1/(3+b) + 0.25/(3+n)`, ranks 2–25 from
   `+0.75/(3+n)`, and a library match ≥ 0.9 always holds rank 1. **Our stage-2 LambdaRank, trained on a mixed-instrument
   holdout, moves rank 1 freely. This is the most likely main cause of our gap.**
2. **A strong fixed PubChem documentation prior.** They order candidates by `S = z(fp) + 0.15·pop`, with
   pop = ln(1+substance records) + ln(1+PubMed articles), plus bonuses: +1.0 natural-product DB, +0.5 spectral-library
   depositor, +0.5·ln(1+synonyms). The 200 best-documented structures in the mass window are always shortlisted.
   - Gains: panel MRR 0.512 → 0.951 for the PubChem channel; LB +0.010.
   - We only learn popularity as a stage-2 feature, after an FP-only prefilter to 4,000 candidates. Well-documented
     true answers may already be gone by then.
3. **Gated PubChem merge:** used only when lib_max < 0.9. PubChem candidates take slots 2,4,6,8,10, or reach rank 1
   when the margin is > 150 or S > 6 and pop ≥ 5.
4. **Exact-metric dedup:** stereo removed, then tautomer canonicalisation, then InChIKey14, with backfill of the freed
   slots. About 8 % of molecules had a tautomer copy of the truth.
5. **External library rank-1 overlay:** sqrt cosine ≥ 0.80, ≥ 4 peaks, 10 ppm + 0.002 Da, only when lib_max < 0.9.
   Gain 0.478 → 0.484. The provenance of takumuhata/casmi26-extlib is unclear; MassBank harmonized is fine.
6. **Test-set network rerank:** link test molecules (modified cosine ≥ 0.6, ≥ 6 peaks) and add neighbour Tanimoto
   support, `z(−log rank) + 0.35·z(N)`. Gain 0.487 → 0.492, LB-tuned, 1–2 molecules.
7. **Validation:** tune on the 250 timsTOF natural products in train (`enveda-np-examples`), not on a random holdout.
   Random-holdout gains did not transfer for anyone, and the popularity prior is heavily overrated on library
   molecules (thread 748068).

What did not work for them: generated-candidate insertion, learned isomer rerankers, longer-trained neural models,
and curated-DB membership flags (they hurt on the LB).

## 4. Options for us
- **A. Fix our own pipeline** with levers 1, 2, 4, 6. Prize-eligible because everything is built by our own code.
- **B. Fork the public 0.477–0.488 stack.** It is much closer to 0.49, but it depends on about 10 third-party
  datasets (some with unclear build code, e.g. extlib). The top 0.494 version also uses private datasets. Prize
  eligibility requires build code for every asset, so this is risky for a prize, fine for rank only.
