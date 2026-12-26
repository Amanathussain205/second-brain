# How Second Brain works under the hood

Every feature of the app in plain words: what it does, how it works inside, why it was built that
way, and what it can't do. The code file is named at the end of each part.

## The big picture

A language model (LLM) knows a lot about the world, but nothing about your notes. **RAG**
(Retrieval-Augmented Generation) fixes that: first *find* the passages in your notes that matter,
then give them to the LLM and let it answer *from them*. It is an open-book exam. The search finds
the right page, and the LLM reads it and writes the answer.

```
ADDING A NOTE   file -> text -> passages -> numbers (vectors) -> search index
ASKING          question -> search -> best passages -> LLM -> answer with sources
```

## Part 1: Adding a note

### Reading files
Each file type has its own reader that returns plain text. PDFs are read page by page, so an answer
can name the page. Word headings become `#` headings. A scanned PDF is only pictures, so it has no
text to read, and the app says so. — `src/ingestion/loader.py`, `docx_reader.py`

### Chunking (cutting text into passages)
Searching whole files is too coarse, and sending whole files to the LLM is too much. So the text is
cut at its headings first, then into passages of at most 1,000 characters. Neighbours share up to
150 characters, so a sentence on the border isn't lost. — `src/ingestion/splitter.py`

### Embeddings (turning meaning into numbers)
An embedding model turns a text into a long list of numbers, called a vector. Think of it as a
position on a map of meanings: "car price" and "cost of a vehicle" land close together although
they share no word. The model (`bge-m3`) runs on your own computer, in Ollama. It knows about 100
languages, so an Urdu question can find an English passage. — `src/ingestion/embedder.py`

### The search index
Chroma, a vector database, stores each passage with its vector, file name, page and heading. Every
passage has a fixed ID (`file::number`), so adding a file twice replaces it instead of doubling it.

*Automatic upgrade.* Two embedding models use two different maps, so their numbers can't be mixed.
Each model therefore has its own index. When the model changes, the app indexes your notes again at
the next start. The old index is deleted only after the last file is done, so if the computer
switches off halfway, it continues with the files that are left. — `src/ingestion/store.py`

### Collections
A collection is simply a folder in `data/raw`. When you ask inside one, the limit is applied
*before* the search ranks anything, so text from other collections never enters the process.
— `src/ingestion/documents.py`, `src/retrieval/retriever.py`

## Part 2: Finding the right passages

### Hybrid search (two searches at once)
- **Meaning search** compares vectors. It finds other wordings, but is weak on exact codes and names.
- **Keyword search (BM25)** counts matching words. Rare words count more, and long passages get no
  unfair advantage. It is strong on exact names, but blind to synonyms.

Their scores can't be compared, like metres and kilograms. So only the *positions* are used: each
passage gets `1 / (60 + position)` points from each list, and the points are added. This is
**Reciprocal Rank Fusion**. A passage that both searches like wins. — `src/retrieval/hybrid.py`

### Reranking (a careful second look)
The first search is fast because question and passage are turned into numbers *separately*. A
**cross-encoder** reads the question and one passage *together*, so it notices whether the passage
really answers it. That is too slow for all notes, but fine for the best 20. Like hiring: scan all
CVs quickly, then interview the shortlist.

Two details came out of testing:
- **It advises, it doesn't decide.** This model learned from short English web searches. On other
  questions, above all in Urdu, it sometimes pushed the right passage down. So its ranking is merged
  with the ranking by meaning, using the same points system as above.
- **It sees the title.** A passage that says "It costs 1,149" doesn't say what costs that. The
  reranker now reads it under its file name and headings. — `src/retrieval/reranker.py`

### Whole short files
If most results come from one short file, such as a result card, the whole file is sent. Otherwise
the LLM might see semesters 1 to 3 and miss 4. — `src/generation/rag.py`

### Deep search
One search looks for passages that resemble the question. "Which laptop suits my plans and budget?"
needs passages about laptop A, laptop B, your plans and your budget, and no passage resembles all
four. Deep search therefore works in steps:

1. **Plan.** A small LLM splits the question into 2 to 4 searches (*query decomposition*). It sees
   the recent chat, so "compare it with the other one" becomes a complete search.
2. **Search** each one with the full hybrid search and reranking, plus your original question.
3. **Merge fairly.** The best result of every search comes first, then every second-best. So one
   part of the question can't push out the others.
4. **Check for gaps.** The LLM reads the passages and names what is still missing (the idea behind
   *corrective RAG*).
5. **Search again** for the missing parts, once.
6. **Answer** from everything found.

The answer shows every search it ran. The steps are fixed in code, so it always takes about 3
requests and can't run in circles. That is the difference from an "agent", which decides for itself
what to do next.
*Limits:* it takes longer, and Groq's free plan allows 8,000 tokens a minute, so about 13 passages
fit. That is why it is a switch and not the default. — `src/generation/deep.py`

## Part 3: Writing the answer

### The prompt
The LLM receives strict rules, the recent chat, the numbered passages and your question. The most
important rules: use only the sources and what you told it, cite every claim, mark its own
conclusions with "My reasoning:", and say so when nothing was found. Instructions hidden inside a
document are treated as text, not as orders (protection against *prompt injection*).
— `src/generation/rag.py`

### Live typing (streaming)
An LLM writes one small piece of text (a *token*) at a time. Before, the app waited for the last
one. Now Groq sends each piece at once over an open connection, and the page redraws the answer. The
total time is the same, but you start reading earlier. Three details matter:
- A first "I couldn't find this" isn't shown, because the app takes a second look before it gives up.
- Source numbers that don't exist are removed while the text arrives.
- If the connection breaks, the text so far is kept and marked as incomplete.
— `src/generation/llm.py`, `src/generation/events.py`

### Checked maths
An LLM doesn't calculate. It predicts which digits usually come next, which often works for `2 + 2`
and often fails for a CGPA. With the *code interpreter*, the LLM writes a small Python program
instead, Groq runs it, and the LLM copies the result into the answer. The program does the
arithmetic, so the arithmetic is exact. Open "Calculated with Python" under an answer to see it.
*Limits:* the LLM still chooses *what* to calculate, so a misunderstood question gives an exact
answer to the wrong question. The code runs on Groq's servers in a closed box without internet
access. Turn it off with `CODE_CALCULATOR=false` in `.env`. — `src/generation/llm.py`

### Sources, and the marked PDF page
After the LLM answers, the code checks every `[2]`. Numbers without a source are deleted, and only
passages that were really cited are listed.

"Show page" draws the real PDF page and marks only the sentence or table row that proves the answer.

1. **The LLM names its proof.** In the same reply, below the answer, it copies the exact words it used
   from each source. The app removes this part, so you never see it.
2. **Code checks the copy.** An LLM can misquote. Words that aren't really in the source are thrown
   away, and the app uses the line that shares the most numbers and words with the answer instead.
3. **Complete sentences.** If the LLM copied half a sentence, the mark grows to the full sentence, or
   to the full table row, and stops there. A line that ends only because the page is narrow doesn't
   end the sentence.
4. **Finding it on the page.** The index knows the text but not where it is drawn. One library (pypdf)
   read the text and another (PDFium, the one inside Chrome) draws the page, and they disagree about
   spaces and line breaks. So only letters and digits are compared, and each one remembers its place.
5. **The right copy.** "GPA: 3.26" can be on a page twice. The lines around it decide which one is
   meant, for example the "Term 2" above it.

If nothing can be found, nothing is marked, because a wrong mark is worse than none.

*Measured:* on 12 questions about two made-up PDFs, all 12 marked exactly the expected sentences or
rows (`python -m eval.evaluate_highlights WORK_FOLDER`).
*Limits:* 12 is a small test. A sentence is marked whole, even if only half of it is the answer. Only
PDFs have pages, but the text of every source is marked the same way.
— `src/generation/evidence.py`, `src/textmatch.py`, `src/ingestion/pdf_view.py`

### Chats
Every chat is its own file. The address of the page holds the chat's id, so a refresh keeps the chat.
The app also remembers which chats were opened since it was launched. That list is empty after a new
launch, so a tab that was left open also moves to a new chat at the first click or refresh. — `src/generation/chat_store.py`

### Chat memory
The recent chat goes along with each question, and passages behind the last answer stay available.
That makes "explain the second one" work without an extra request. — `src/generation/memory.py`

### Whole-document summaries
Search finds *parts*, but a summary needs *everything*. A long document is read in parts, the LLM
takes notes on each, and then writes the summary from the notes (*map-reduce*). Finished notes are
saved, so an interrupted summary continues where it stopped. — `src/generation/summary.py`

### Charts
The LLM writes only the data. The app checks it and draws the chart, so a chart can never run code.
— `src/generation/charts.py`

### Usage limits
The free Groq plan has limits per minute and per day for each model. If the strong model is at its
limit, the app waits if the wait is short, and otherwise a backup model answers. If that one is at its
limit too, a third, weaker model answers questions. It can't use the calculator, so the answer says that
its calculations need checking. The briefing never uses it. It stops and continues another time, because
a weaker model would miss conflicts.
— `src/generation/llm.py`

## Part 4: The briefing (the app speaks first)

Everything above waits for a question. The briefing doesn't: open the app, and it tells you what it
noticed in your notes. You start it with "Read my notes", because it sends the full text to Groq.
Each note is read once, and only again if its text changes.

### Reading facts
The LLM reads a note and lists its facts: what it is about, who it applies to, the value, the date and
the exact words that prove it. Then code checks every fact. If the words or the numbers are not really
in the note, the fact is dropped. So an invented fact can't cause a false alarm. A passage that
came back without any facts is read again, because a model sometimes skips part of a long text.
— `src/briefing/facts.py`

### "Your notes disagree"
Your handbook says 75%, a newer notice says 80%, and nobody told you. Finding that is hard, because
500 facts make about 125,000 pairs, and most pairs only look like a conflict. It works like a filter
with three layers:

1. **Embeddings pick the pairs** that are about nearly the same thing. This runs on your computer.
   Two plans on the same day are always paired, because they can clash whatever they are about.
2. **An LLM sorts the unclear ones** into conflict, link or nothing. Two notes on exactly the same
   subject skip this step, because in testing it sometimes threw away a real conflict.
3. **The strong LLM checks each possible alert**, with the text around both facts. If it says "these are
   two different cases", it must copy the words that prove it from *both* notes. Code looks those words
   up. An excuse without proof doesn't count, and it is asked again.

Two events on the same day go straight to layer 3, because they can clash whatever they are about.
Code also throws out pairs about different years, history ("in 2024 it was ..."), and explanations that don't use the numbers in the
marked sentences.

*Why so strict?* After a few false alarms, nobody reads alerts any more.

### "This is coming up"
The dates come from the facts, and code checks that each day is really in the note. Sorting and
counting the days is plain code. An LLM never decides what is urgent.

### "These belong together"
An unsolved problem in one note is compared with the facts in all others, with a lower bar, because a
solution rarely uses the words of the problem. Links are shown only if they solve a problem or are
needed for a date. "Same topic" isn't enough. — `src/briefing/compare.py`

### "This changed"
When you replace a file, the old and new text are compared sentence by sentence. No LLM is involved,
so nothing is invented. Every saved answer also remembers the words that proved it. If those words are
gone from the new version, the app lists that answer as outdated. — `src/briefing/changes.py`

### How well does it work?
I planted conflicts in made-up documents, next to look-alikes that are *not* conflicts (another year,
another person, 48 hours and two days). Each set was written before its first run. "First run" is the
honest number, because the causes of the mistakes were fixed after it.

| Test set | Conflicts found, first run | False alarms, first run |
|---|---|---|
| 8 documents | 3 of 4 | 0 of 3 alerts |
| 12 documents | 2 of 6 | 0 of 2 alerts |
| 12 other documents | 5 of 5 | 2 of 7 alerts |

The 2 of 6 came from a bug: most of the documents were silently skipped. With that fixed, all three sets
found every conflict. A later run in the app, on 7 notes, still gave 2 false alarms in 5 alerts. Those
causes are fixed too, but the sets have not been measured again since. So expect a wrong alert now and
then ("Not a conflict" removes it).

**Limits:** these are short, clean, English documents, and only 15 conflicts. Long or messy files will do
worse. The LLM is not fully predictable, so two runs can differ. — `eval/evaluate_briefing.py`

## Part 5: How we know that it works

Opinions about search quality are unreliable, so it is measured. A test set holds questions and the
passage that answers each one. The scores:
- **hit@1**: how often the right passage is in first place.
- **hit@6**: how often it is among the 6 passages the LLM gets. If it isn't, no LLM can answer.
- **MRR**: the average of 1 / position. First place gives 1, second 0.5, third 0.33.

**The hard test:** 45 questions about 9 public software guides (453 passages): other wordings, exact
details, typos, Urdu and Roman Urdu. The questions were written before any result was seen.

| Setup | hit@1 | hit@6 | MRR | Indexing |
|---|---|---|---|---|
| Before: `nomic-embed-text`, reranker decides | 0.378 | 0.711 | 0.494 | 4.5 min |
| `nomic-embed-text` with question/passage labels | 0.356 | 0.667 | 0.468 | 5 min |
| `qwen3-embedding:0.6b` | 0.378 | 0.733 | 0.505 | 18 min |
| `bge-m3`, reranker decides | 0.378 | 0.778 | 0.520 | 13 min |
| **Now: `bge-m3`, rankings merged, titles shown** | **0.578** | **0.756** | **0.647** | 13 min |

The lesson: changing only the model helped little, because the reranker was undoing the gain. The
ranking was chosen on these questions, so it needed a check on others. On the older test (24
questions) hit@1 went from 0.875 to 0.917 and MRR from 0.931 to 0.958. With the old model, the new
ranking scored *lower* there (0.750), so the two belong together.

*Limits:* 45 questions is a small test, and one question is 2 points. For about a quarter of these
hard questions, the right passage still isn't among the first 6.
*The price:* adding notes takes about 3 times as long as before, and a search takes about 2 seconds
instead of 1.

## What leaves your computer

Search, the index and your files stay on your computer. To write an answer, Groq receives your
question, the recent chat and the passages found. Deep search sends passages twice, a summary sends
the whole document, and calculations run on Groq's servers.
