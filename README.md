# Phonological & Orthographic Encoding in Vietnamese (*Chữ Quốc Ngữ*): A Computational Micro-Study

**Author:** Yuxuan Chen (Emily)  
**Tags:** `Computational Linguistics` `Phonology` `Orthography` `Vietnamese` `Cross-Lingual Analysis`

## 1. Research Question
How does the same spoken language encode phonological and semantic information when transitioning from morphosyllabic characters (*Chữ Hán* / *Chữ Nôm*) to a diacritic-rich Latin alphabet (*Chữ Quốc Ngữ*), and what are the measurable computational trade-offs in **tone distribution**, **keyboard input encoding (Telex)**, and **token segmentation** compared to Mandarin Chinese?

## 2. Methodology & Script Overview
`vietnamese_tone_and_encoding_analysis_v2.py` implements a lightweight NLP & orthographic analysis pipeline:
1. **Unicode-Aware Tone Classification (`detect_token_tone`)**: Parses both precomposed Vietnamese Unicode codepoints and NFD combining diacritical marks (`U+0300`, `U+0301`, `U+0309`, `U+0303`, `U+0323`) to classify syllables across all six Hanoi standard tones (*Ngang, Huyền, Sắc, Hỏi, Ngã, Nặng*).
2. **Telex ASCII Input Simulation (`simulate_telex_keystrokes`)**: Maps 2D stacked vowel/tone diacritics into 1D ASCII keystroke sequences (e.g., `Việt` → `Vieetj`) to quantify input expansion overhead.
3. **Parallel Corpus Contrast (`analyze_corpus`)**: Compares whitespace-delimited syllable tokens in Vietnamese against unsegmented character streams in parallel Chinese text.

## 3. Key Quantitative Findings (Parallel Corpus Benchmark)
* **Asymmetric Tone Frequency**: Unmarked *Ngang* (24.4%) and rising *Sắc* (22.4%) account for nearly half of all syllable occurrences, whereas glottalized/creaky *Ngã* (8.1%) and dipping *Hỏi* (10.4%) occur least frequently.
* **Telex Input Overhead**: Encoding 1,334 displayed Vietnamese characters requires 1,872 ASCII keystrokes, yielding a **1.403x keystroke expansion ratio**.
* **Segmentation vs. Vocabulary Density**: Across semantically parallel passages, Vietnamese uses **393 whitespace-separated syllable tokens** (TTR = `0.565`), whereas Chinese uses **455 continuous logographic characters** (TTR = `0.510`) that require downstream Chinese Word Segmentation (CWS) to recover multi-character word boundaries.

## 4. Limitations & Future Extensions
* The current Telex encoder models single-vowel base expansion and tone suffixes; future iterations will incorporate multi-vowel nucleus placement rules (e.g., `oa`, `oe`, `uy`) and scale the benchmark to multi-thousand-sentence parallel corpora (such as TED Talks or Wikipedia dumps) alongside BPE subword tokenizer comparisons.
