# Viva Questions and Answers

## A. Concepts

**1. What is a hallucination in an LLM?**
Generated content that is not supported by reality or by the input. The survey (Huang et al.) separates
*factuality* hallucination, which contradicts verifiable world facts, from *faithfulness* hallucination, which
deviates from the user's instruction or the supplied context. HaluGuard targets faithfulness: is each statement
supported by the user's documents?

**2. Why do LLMs hallucinate?**
The causes span three stages:
* **Training data:** noisy or outdated corpora.
* **Training process:** next-token prediction and RLHF reward fluent, plausible text rather than verified text.
* **Inference:** autoregressive errors compound, and the model has no built-in signal for "I don't know".

RAG adds two more causes: context–memory conflict, and poor retrieval quality.

**3. What is RAG and why doesn't it eliminate hallucination?**
Retrieval-Augmented Generation gives the model retrieved passages at inference time. It reduces knowledge gaps,
but the model can still ignore or misread the context (context–memory conflict). It can also faithfully summarise
*irrelevant* passages (retriever failure). As the survey puts it, RAG *relocates* part of the risk; it doesn't
remove it.

**4. What is the difference between your baseline and your proposed system?**
* **Baseline:** retrieve, generate, answer.
* **Proposed:** retrieve, generate, decompose into claims, verify each claim with NLI, apply a confidence gate
  (answer / retrieve again / abstain), then deliver only supported claims with verified citations.

Both share the same retriever and the same draft, so the measured difference comes from the mitigation layer
alone.

**5. What is claim decomposition and why is it needed?**
Splitting an answer into atomic, independently checkable statements (as in FActScore). A paragraph can be partly
true. Verifying claim by claim makes it possible to keep the true parts and drop the false ones, instead of
accepting or rejecting the whole answer.

**6. What is Natural Language Inference?**
Given a premise and a hypothesis, NLI predicts *entailment* (the premise implies the hypothesis), *contradiction*,
or *neutral*. We use the evidence sentence as the premise and the claim as the hypothesis, which maps directly to
SUPPORTED, CONTRADICTED and INSUFFICIENT.

**7. Why not just use cosine similarity to verify claims?**
Similarity measures *topic*, not *truth*. *"Students need 60 % attendance"* is almost identical to the handbook
sentence stating 75 %, so the cosine is above 0.75, yet the claim is false. A similarity-only verifier also can
never output CONTRADICTED. In our test, the cosine-only verifier reached much lower accuracy and macro-F1 than the
NLI verifier (see TESTING_RESULTS.md).

**8. What is semantic entropy?**
Sample several answers, cluster them by meaning (two answers are equivalent if each entails the other), and
compute entropy over the clusters. High entropy means the model gives semantically different answers, which
signals likely confabulation (Farquhar et al., Nature 2024).

**9. Did you implement Semantic Entropy Probes?**
No. SEPs train a probe on the model's *hidden states*, and cloud APIs don't expose those. We implemented an
optional *black-box* semantic-consistency score (N sampled answers clustered with our NLI model). It is clearly
labelled as an approximation and only runs when an LLM is configured.

**10. What is abstention and why is it useful?**
Declining to answer when the evidence is insufficient. In high-stakes use, "I can't answer reliably from these
documents" is better than a fluent wrong answer. The survey treats calibration and abstention as the decision
layer on top of uncertainty signals.

## B. Design and implementation

**11. Which models do you use, and why these?**
All are small, CPU-friendly models from Hugging Face:
* `all-MiniLM-L6-v2` (22M parameters) for embeddings;
* `ms-marco-MiniLM-L-6-v2` (22M) for re-ranking;
* `nli-deberta-v3-xsmall` (~70M) for NLI.

Together they need about 1 GB of RAM, so the app runs on an 8 GB MacBook Air with no GPU.

**12. Why FAISS `IndexFlatIP`?**
Exact inner-product search over normalised vectors equals cosine similarity. For a few thousand chunks, exact
search takes milliseconds, so approximate indexes (IVF, HNSW) would add tuning without any benefit.

**13. Why hybrid retrieval with BM25?**
Small embedding models blur exact tokens such as model numbers (*X1*), abbreviations (*CGPA*) and numbers. BM25
matches them exactly. The two are complementary.

**14. What is the cross-encoder re-ranker for?**
A bi-encoder embeds the question and the passage separately, so it measures topical similarity. A cross-encoder
reads them *together* and scores whether the passage answers the question. For *"What is the placement rate of
Northbridge graduates?"*, cosine similarity was 0.61 (same college), but the re-ranker scored 0.013. We use that
score as the *evidence answerability* signal in the gate.

**15. How do you prevent fabricated citations?**
* Generated citations that point to non-existent sources are stripped and counted.
* In the final answer, every claim is re-cited to the passage that actually *entails* it, a VeriCite-style check.

**16. How do you detect conflicting documents?**
A claim can be supported by one document and contradicted by another. When that happens it is marked SUPPORTED
with a *conflict* flag, and the final answer shows both sources with a "the documents disagree" note.

**17. What are the heuristic guards?**
Two rules that catch errors small NLI models make:
* **Numeric mismatch:** the evidence talks about the same thing with different numbers.
* **Negation mismatch:** the same statement with flipped polarity.

They run only on single sentences with high content-word overlap.

**18. How is confidence computed?**
A weighted geometric mean of answerability and claim support (plus consistency when available), multiplied by a
contradiction penalty. A geometric mean means every signal must be high; a weighted sum let a true-but-off-topic
answer reach 0.6 in our tests.

**19. What happens when the gate says *retrieve again*?**
It retrieves with twice the k, gives BM25 more weight, excludes passages already seen, regenerates the draft from
the larger pool, and verifies again. If the evidence is still weak, it abstains.

**20. How does the app work without an API key?**
Answers are extractive: the best-answering sentences from the retrieved passages, chosen by the re-ranker.
Retrieval, verification, abstention and evaluation are all local and never call the network.

**21. How do you handle API failures and privacy?**
Every provider error becomes a soft failure and falls back to extractive mode with a notice. Keys live only in
`.env`, never in code. With a provider enabled, only the question and the retrieved passages are sent, and the UI
says so.

**22. Why did the app crash with exit code 139 at first?**
`faiss-cpu` and PyTorch each bundle an OpenMP runtime on macOS. Importing FAISS first made PyTorch's first
forward pass segfault. We fixed the import order in `src/__init__.py`.

## C. Evaluation

**23. How did you evaluate the system?**
With two labelled evaluations:
1. The verifier on 65 hand-labelled claims (accuracy, per-class precision, recall and F1, confusion matrix),
   compared with a cosine-only baseline and an ablation without the guards.
2. Both pipelines on 37 hand-labelled questions in five categories (direct, partial, unanswerable, false premise,
   conflict), measuring correct behaviour, abstentions, the unsupported-answer rate, citations and latency.

**24. How did you avoid tuning on the test set?**
Thresholds were chosen on a separate 20-claim development set and a small probe, then frozen before the test run.
After the test run, no threshold was changed to improve the numbers. Errors are reported as they occurred.

**25. Why not use an LLM as the judge?**
The survey cites evidence that LLM judges are biased and not reliable judges of factuality (JudgeBench; Fu et
al.). We used manual labels as ground truth.

**26. What did the results show?**
See `docs/TESTING_RESULTS.md` for the exact numbers.
* The mitigated pipeline **abstained on unanswerable and false-premise questions** that the baseline always
  answered. It did so **without falsely abstaining on any answerable question**, and it **explicitly flagged every
  conflict**.
* The cost is roughly 4× latency (about 1 s instead of 0.3 s).
* The NLI verifier strongly outperformed cosine similarity.

**27. What are the main failure cases?**
1. **True but off-topic answers.** For *"Who is the principal?"*, the re-ranker judged a passage about the college
   as answerable. The delivered claims were true but didn't answer the question, and verification can't catch
   that.
2. **Closed-world NLI errors.** Facts that are simply absent from the documents (Jupiter's moon count) were
   sometimes labelled CONTRADICTED instead of INSUFFICIENT.
3. **Coreference.** NLI didn't link *"the purifier"* with *"the Pure X1"*.

**28. Is your test set big enough?**
It is enough to demonstrate and measure behaviour differences on a controlled corpus, but not to make general
claims. 37 questions and 65 claims is small, and three of the four documents are synthetic. A larger benchmark
(RAGTruth, HaluEval) is future work.

**29. Why are three of your documents fictional?**
So an LLM can't answer from its memory. Correct answers then have to come from retrieval, which makes unsupported
claims and context–memory conflicts observable.

**30. What is the time and memory cost?**
* Evaluation peak memory is about 1 GB.
* An average mitigated answer takes about 1 s offline, against about 0.3 s for the baseline (TESTING_RESULTS.md).
* Model loading takes a few seconds after the first download.

## D. Extension questions

**31. How would you improve verification accuracy?**
* Use a larger NLI model (DeBERTa-v3-base/large, or AlignScore).
* Use an LLM-based verifier as a second opinion.
* Add coreference resolution before NLI.
* Train a calibrated classifier on top of the NLI probabilities.

**32. How would this scale to thousands of documents?**
* Swap `IndexFlatIP` for HNSW or IVF.
* Store metadata in SQLite.
* Embed asynchronously in a background job.
* Cache verification results per (claim, passage) pair.
