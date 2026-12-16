- Demo: [https://saplex-lemon.pages.dev/en/](https://saplex-lemon.pages.dev/en/)
- Code (GitHub): [https://github.com/s4piru/saplex-ja](https://github.com/s4piru/saplex-ja)
- Model weights (Hugging Face): [https://huggingface.co/s4piru/saplex-ja](https://huggingface.co/s4piru/saplex-ja)
- Comments and corrections: [s4piru@gmail.com](mailto:s4piru@gmail.com)

---

<table-of-contents />

---

# 0. Background: what is "full duplex"?

## 0.1 People do not take turns when they talk

When one side can only listen while the other side is talking, the channel is <b>half duplex</b>. When two people can talk at the same time and both voices still get through, it is <b>full duplex</b>.

Human conversation is full duplex. While the other person is talking, we give backchannels such as 「うん」 ("uh-huh") and 「へえ」 ("oh, really"), and when we notice a mistake we interrupt in the middle. The change of speaker is also very fast. A study of 10 languages measured the gap before the answer to yes/no questions and found that gaps cluster around 0 milliseconds. The mean for Japanese was +7 milliseconds, the shortest of the 10 languages (Stivers et al., 2009). If we waited for the other person to finish before starting to think, we could not be this fast. We are already preparing what to say next while we listen.

## 0.2 How voice assistants have been built so far

Most voice assistants have been built by chaining the following 4 parts in sequence. This design is called a <b>cascade</b>.

```mermaid
flowchart LR
    M1["Microphone"] --> V["VAD<br/>detects whether there is voice"]
    V --> S["Speech recognition<br/>voice to text"]
    S --> L["LLM<br/>writes the reply text"]
    L --> T["Speech synthesis<br/>text to voice"]
    T --> SP1["Speaker"]
```

- <b>VAD</b> (Voice Activity Detection) is the part that decides whether a sound contains voice. The basic design uses its output and treats "no voice for a set time" as the end of the user's speech. (Some recent systems add a part that guesses the end of speech from what is being said.)
- <b>Speech recognition</b> turns voice into text.
- An <b>LLM</b> (large language model) writes the reply as text.
- <b>Speech synthesis</b> (TTS) turns the reply text into voice.

This design has 3 weaknesses that come from its structure. The paper on Moshi, a well-known full-duplex model, points out the same issues.

1. <b>It is slow.</b> The audio passes through the parts one after another, so the delays add up.
2. <b>Information that does not become text is lost.</b> Tone of voice, laughter, sighs and so on disappear the moment speech is turned into text.
3. <b>It cannot handle overlap.</b> It assumes the exchange "the other person finishes → I speak", so it is poor at backchannels, interruptions and hesitations.

## 0.3 The idea of a full-duplex model

A full-duplex model cuts time into small slices (<b>frames</b>) and, in every slice, listens and speaks at the same time. In saplex-ja a frame is 80 milliseconds, so 1 second is 12.5 frames.

```mermaid
flowchart LR
    M2["Microphone"] -->|"1 slice every 80 ms"| F["Full-duplex model<br/>listening and speaking<br/>happen in the same slice"]
    F -->|"1 slice every 80 ms"| SP2["Speaker"]
    F -->|"what it output just before"| F
```

In every frame, the model itself decides one of the following: "stay silent and listen for now", "start speaking", "say the next word", "pause briefly" or "stop speaking". saplex-ja has no separate part (VAD) that detects the end of the user's speech. The model also learns, through training, when to speak and when to stay silent.

The rest of this article is about how we made this "decision every 80 milliseconds" work in Japanese.

---

# 1. What we built

## 1.1 In one sentence

saplex-ja is a Japanese implementation of the method in the paper "An LLM Is All You Need" (arXiv:2611.14774, November 2026). The paper's claim can be summarised as follows.

> A general-purpose LLM that understands speech can be turned into a full-duplex spoken dialogue system that works at the level of words, by keeping the LLM <b>frozen</b> (without changing its weights) and only adding small trained parts.

"Frozen" means that the model's weights (the numbers set by training) are never updated. New abilities can be added without breaking the knowledge and the way of speaking that the original LLM already has.

The paper trained about 97.4 million parameters, about 0.3% of the roughly 30B (30 billion) in the LLM itself. It reports that training the thinker (explained below) took about 30 GPU hours (on 1 GPU called B200; this excludes data generation and evaluation, and the 2.65 hours of training for the voice side).

Many full-duplex models train a large model from end to end on tens of thousands of hours of speech. There are earlier methods that freeze the LLM, such as Freeze-Omni, but the paper names as its novelty that the frozen LLM itself (with small added parts) decides every 80 milliseconds, at the level of words, whether to "speak or stay silent" (the paper writes "to our knowledge, there is no prior work").

The paper covers English only. What is public is the inference code (the code that runs the model) and the English weights; the training code and training data are not in the public repository. The license of the English weights is not yet decided.

So in saplex-ja we did the following.

- <b>Rewrote</b> the training code and the data generation code from the paper's description and the public inference code.
- <b>Redesigned</b> them for Japanese.
- Did not use the English weights, not even as initial values, and trained the Japanese weights ourselves.

This is not a reproduction of the paper. It is a port of the paper to Japanese and a reimplementation of the parts that are not public.

Here, in a few words, is how we see it after finishing. The current design is the paper's recipe plus an ear borrowed from a study called D2 and a head inspired by a study called KAME. "When to speak" could be learned to some extent from little data, but weaknesses remain in intelligence and in the voice. Next, we plan to take D2's recipe as the base and extend it. Why we started from this paper, and the good and bad points of the current design, are in 2.4; what we want to do next is in chapter 8.

## 1.2 Overview of the parts

First, we explain just 2 terms.

- A <b>token</b> is the smallest unit an LLM uses to handle text. In Japanese, 1 character or a group of a few characters becomes 1 token. In saplex-ja there were about 0.58 tokens per mora. A mora is a Japanese beat, roughly the length of the sound of 1 kana character (「きゃ」 ("kya") is 2 characters and 1 mora).
- <b>Mimi</b> is an "audio codec" that compresses speech into 8 numbers (codes) every 80 milliseconds and can turn them back into speech. It was made for Moshi.

```mermaid
flowchart LR
    MIC["Microphone<br/>24 kHz"] --> EAR["Ear<br/>80 ms of sound to a sequence of numbers"]
    EAR --> TH["thinker<br/>frozen LLM + small trained parts"]
    TH -->|"1 token per frame"| TK["talker<br/>tokens to voice codes"]
    TK --> DEC["Mimi decoder<br/>codes to waveform"]
    DEC --> SPK["Speaker"]
    TH -->|"the token it output goes back as input for the next frame"| TH
    MIC -.-> EAR2["The LLM's own ear"]
    EAR2 -.-> HEAD["Head (smart mode only)<br/>the same LLM used without the trained parts"]
    HEAD -.->|"only when the thinker delegates the answer: a script (up to 40 tokens)"| TH
```

- <b>thinker</b>: the frozen LLM (Qwen3-Omni-30B-A3B-Instruct) with small trained parts added. Its job is to decide what to say and when. Every 80 milliseconds it reads 1 frame of the user's speech and the token it output just before, and outputs 1 next token. A token is either a "piece of a word" or 1 of 17 special tokens that express timing.
- <b>Ear</b>: the part that turns the user's speech into a form the thinker can read (1 sequence of numbers per frame, called a vector).
- <b>talker</b>: the model that turns the token sequence output by the thinker into voice codes. It starts from LLM-jp-Moshi-v1, a Japanese full-duplex model. Another model that meets some conditions should also work as the starting point (A.9; LLM-jp-Moshi-v1 is the only one we tried).
- <b>Mimi decoder</b>: turns the codes output by the talker back into a sound waveform.
- <b>Head</b> (smart mode only): uses the same LLM as the thinker in its plain state, with the trained parts removed, and writes the answer to a question as a "script". The thinker receives the script and reads it aloud. Chapter 4 explains this.

## 1.3 What we took from the paper as it is, and what we changed

| Item | The paper | saplex-ja |
| --- | --- | --- |
| Base LLM | Qwen3-Omni-30B-A3B (frozen) | Same |
| Frame | 80 milliseconds (12.5 per second) | Same |
| Timing tokens | 17 | Same (checked against the authors' code with the same inputs; no difference) |
| How far text runs ahead of sound | 3 frames (240 milliseconds) | Same |
| Language | English | Japanese |
| Unit that timing is attached to | English words | <b>Bunsetsu</b> (a Japanese phrase unit, chunks such as 「明日は」 ("tomorrow") and 「晴れです」 ("will be sunny")) |
| Ear | A converter that reads Mimi codes | <b>The LLM's own audio encoder, rebuilt so that it can listen every 80 milliseconds</b> |
| Starting point of the talker | An English model (an improved version of Moshi) | The Japanese LLM-jp-Moshi-v1 |
| Training data | Not public | Conversations synthesised with open models, and public real speech (user side only) |
| Separate path that writes answers | None | <b>Head</b> (not in the paper; added with inspiration from a study called KAME) |
| Character restriction | None | A mask that only allows characters used in Japanese sentences |

The 3 items in bold (bunsetsu, the ear, the head) are where the Japanese version changes the design a lot. The reason for changing the ear is explained under "turning point" in 2.3. Of these, the ear and the head are not only our own ideas. The way the ear is built was inspired by a study called D2 (MIT and the MIT-IBM Watson AI Lab), and the idea of adding a head was inspired by a study called KAME (Sakana AI). A.7 and A.10 describe what we borrowed and what we changed.

We added the character mask because, when we made the frozen LLM reply in Japanese, 23.6% of the replies (13.2% if replies made only of line breaks or spaces are excluded) contained characters other than kana, kanji and punctuation. We prevent it from outputting characters that cannot be voiced in the first place.

---

# 2. Why we built it

## 2.1 There are few full-duplex models that can be used openly in Japanese

As far as we found, these are the Japanese full-duplex spoken dialogue models with public weights (as of December 2026).

| Model | Released | How it was built | License |
| --- | --- | --- | --- |
| J-Moshi / J-Moshi-ext (Nagoya University) | January 2025 (paper in June) | The English full-duplex model Moshi, pre-trained on the training part of the Japanese dialogue speech corpus J-CHAT (about 60,000 hours) and finished on 344 hours of stereo dialogue. ext adds 602 hours of synthetic data | CC BY-NC 4.0 (no commercial use, for research) |
| LLM-jp-Moshi-v1 (NII) | February 2026 | Moshi, pre-trained on about 69,000 hours of J-CHAT and finished on about 1,000 hours of Zoom chats | Apache-2.0 (commercial use allowed) |
| aunvox-duplex-ja (genai-craft) | August 2026 | The Chinese and English full-duplex model Lychee-FD (about 13B), further trained in Japanese. The content of replies is written by a separate LLM | Own license (free for non-commercial use, commercial use needs permission; access by application) |
| Haru-4B (higurashi) | November 2026 | A 4B LLM as the base, pre-trained on more than 40 million hours of speech. Uses 133-millisecond frames and handles speech as continuous values, not codes | Apache-2.0 (released for research) |
| Haru-122B-A10B-Preview (higurashi) | December 2026 | A preview version built on a 122B LLM | Apache-2.0 (released for research) |

In its paper, J-Moshi describes itself as "the first publicly available Japanese full-duplex model". NII describes LLM-jp-Moshi-v1 as "the world's first Japanese full-duplex spoken dialogue model that can be used commercially". If NII's description is right, the first Japanese full-duplex model (with public weights) that can also be used commercially appeared in February 2026, and there are still only a handful of choices.

And all of those whose building method is published retrain a model on a large amount of speech. They need tens of thousands to tens of millions of hours of speech and many GPUs (J-Moshi's pre-training is reported as 128 V100 GPUs for 36 hours, and Haru-4B's as 256 B200 GPUs for about 8 days). Rebuilding from the base is not realistic for an individual or a small team. Fine-tuning a released model is possible (J-Moshi's finishing training took 2 hours on 16 V100 GPUs, and its training code is public). But switching the base to a newer LLM again needs training on a large amount of speech.

## 2.2 The paper's method might let us build one on a small scale

The method of "An LLM Is All You Need" works the other way round. It borrows intelligence as it is from an existing LLM and only adds the ability to know "when to speak". According to the paper, one training run uses at most tens of thousands of dialogues (in the paper's table, about 1,150 hours for the largest training run), and training the thinker takes about 30 GPU hours in total.

If this method also works in Japanese, we can hope for the following.

- A Japanese full-duplex model can be rebuilt <b>on an individual's budget</b>.
- When the base LLM gets better, the same recipe <b>makes the model smarter along with it</b>.
- If we publish how it is built (the code, how the data is made, how it is evaluated), <b>others can follow the same path</b>.

Checking this was the goal of the project. To give the result first: "it works, with the change of replacing the ear, but it also has clear weaknesses". The shape of a conversation, replying quickly and stopping in most cases when interrupted, could be learned quite well from little data (the stop rate is 70–82% in our own evaluation of fast mode, short of the 90% target; on fdb-ja (3.2), the Japanese benchmark we built, it is 86–88%). On the other hand, problems remained in the naturalness of the voice, the reading of kanji and the response to backchannels. Chapter 5 describes them in detail.

## 2.3 How we went about it (about 2 weeks of progress)

We worked from a plan and pass conditions written in advance, and left the implementation and the experiments to a coding agent (Claude Code). A human decides the budget limit, which data and models may be used, and whether to release. At each stage we set pass conditions and measured them; conditions that were not met were sometimes carried forward as a "known limitation" after recording the reason. Most of those decisions were made by the agent, to which a human had delegated them. The main points of the progress are as follows.

<b>(1) Verification.</b> First, we checked that the authors' English demo runs in real time on a cloud GPU (NVIDIA H200, a large one with 141 GB of memory), and that the frozen LLM can understand Japanese speech.

<b>(2) How to make the data, and a prototype talker.</b> We built a pipeline that synthesises conversations. We compared units for attaching timing and chose the bunsetsu (with splitting at punctuation, 140 of 189 replies did not fit the rules; with bunsetsu, 0 did). The prototype talker had a kana character error rate of 11.2%. The kana character error rate is the share of errors when the talker's voice is turned into text by speech recognition, converted to kana, and compared with the correct text (explained in 5.1).

<b>(3) Training in stages.</b> Following the paper's curriculum, we trained in this order: listening → timing of pauses → two-person conversation → interruptions and backchannels. The final talker has a kana character error rate of 7.98%.

<b>(4) Turning point: it had the shape of a conversation, but it was not listening to the content.</b> The model up to this point (below, "the first model") replied quickly to the voices used in training. But to voices it had never heard, it was slow to start speaking (without a correction, it replied to only 12 of 30 questions in a different synthetic voice). So we ran it with a correction that made the start-of-speech signal easier to choose. Then we ran a "fact test", in which the model must answer using numbers, times and names the user said, and got the following results.

| Fact test (dev set) | The first model | The same LLM used as it is, not as full duplex |
| --- | --- | --- |
| Synthetic speech, 120 questions | 12 | 113 |
| Real speech (Common Voice), 51 questions | 0 | 39 |

Common Voice is a collection of read speech by members of the public, gathered by Mozilla. "Used as it is" means the ordinary way of using it (below, "turn-based"): the LLM hears the speech all at once after the user has finished speaking, and then answers.

The first model did reply, but its replies were generic answers in line with the persona it was given, and did not take into account what the other person had said. Used turn-based, the same LLM answers 113 of 120 questions on synthetic speech and 39 of 51 even on real speech. So we concluded that the intelligence was enough and that <b>the ear was not passing on the content</b>.

<b>(5) The replan.</b> So we rebuilt the plan. There were 3 main changes.

- <b>Replace the ear.</b> We dropped the paper's ear (a converter that reads Mimi codes) and rebuilt the LLM's own audio encoder (its original ear) so that, even when it listens 80 milliseconds at a time, it gives output similar to the original. This approach was inspired by another paper, D2 (A.7). Training a model by making the rebuilt encoder (the student) imitate the output of the original encoder (the teacher) is called <b>distillation</b>. The character error rate on real speech (Common Voice) (the share of characters that are wrong when compared with the correct sentence) fell from 58.0% with the best setting of the Mimi ear to 19.8%.
- <b>Mix real speech into the user side.</b> In the first model, all user voices in the conversation data were synthetic speech. In the later stages of training (conversation, interruptions, backchannels), we made the user side real human voices (J-CHAT, Common Voice) in half to a little over 60% of the training examples. The agent side's voice stays synthetic.
- <b>Add a head.</b> For facts that the real-time thinker cannot answer, we added a path in which the same LLM writes the answer turn-based and the thinker reads it. The design of putting a slow but smart model behind a fast-speaking model and passing it the answers was inspired by another study, KAME (A.10).

<b>(6) Results.</b> In the fact test, the model after the replacement was far better than the first model. On an evaluation set that we decided never to look at until the final judgement (below, the "sealed set"), correct answers on synthetic speech rose from 12.5% to 62.5%, and on real speech from 2 to 12 of 45 questions (24 in smart mode). On the other hand, the timing of starting to speak and of interruptions, as far as we can compare on the dev set, got better in some ways and worse in others (with some voices it stopped more readily when interrupted, and it started speaking more often in the middle of a long utterance by the user). Deep dive C (Evaluation) gives the details.

## 2.4 Looking back: why we started from this paper, and how the current design turned out

<b>Why we started from this paper.</b> It began with work. In my job, I work on building natural full-duplex spoken dialogue. That is how I came across this paper and became interested, and I decided to try it in Japanese as a personal project, separate from my job. Among the many approaches, there are 3 reasons I started from this paper.

- <b>It can be tried on a small scale.</b> The LLM is frozen, and the paper reports about 30 GPU-hours for training the thinker (2.2). That is a scale one person's budget can check.
- <b>The inference code is public.</b> With the inference code at hand, we could write the training side while checking the order of tokens and of processing against the authors' implementation (1.3).
- <b>The design handles "when to speak" directly.</b> Speaking, staying silent, pausing and yielding to the other person are expressed with 17 tokens, so timing is easy to measure and to fix.

<b>Good points of the current design.</b>

- <b>The shape of conversation is learned from little data.</b> On fdb-ja, it always started speaking when its turn came (all 150 items), the median time to reply was about 0.8 seconds, and the share of interruptions where it stopped was 86–88%, the highest among the models compared (the gap to J-Moshi-ext is within a statistical tie; 3.2, 3.3).
- <b>It is cheap.</b> Training itself is about 90 dollars, and redoing the final procedure, including making the data and evaluating, is estimated at about 770 dollars (6.2).
- <b>The LLM is not rewritten.</b> The added parts are small, and removing them gives back the original LLM. The same weights can also be used as the head as they are (4.2).

<b>Bad points of the current design.</b>

- <b>Going full duplex loses much of the intelligence.</b> On the fact test with real speech, where the same LLM used turn-based answers 35 of 45 questions, fast mode answers 12. Adding the head brings it back to 24, but adds problems of its own, such as copying errors from the script and reading the script on after being interrupted (4.3).
- <b>The voice and the readings are weak.</b> The voice is robotic and it misreads kanji. We think the main cause is that the talker is prepared separately and trained on a single synthetic voice (an estimate; 5.1, 5.2).
- <b>Timing has weak spots too.</b> It sometimes stops speaking in reaction to an "uh-huh" in the middle of its reply (5.5), and it sometimes starts speaking while the user is hesitating (25–40% on fdb-ja; 5.6).

<b>The direction from here.</b> Of the bad points, we think intelligence and the voice may improve more by rethinking the base than by adding data to the current design (for the voice, good data is still needed even if the base changes). So next we plan to take D2's recipe as the base and extend it by bringing in the good parts of this paper. What we want to do is in chapter 8, and a comparison with the numbers in the D2 paper is in A.13.

---

# 3. How it differs from existing models

## 3.1 Differences in how they are built

|  | Moshi family (J-Moshi, LLM-jp-Moshi-v1) | Haru | saplex-ja (the paper's method) |
| --- | --- | --- | --- |
| Where the intelligence comes from | Moshi, which is built on an English text LLM (7B), retrained from end to end on Japanese speech | An LLM as the base, retrained on a large amount of speech | An existing LLM used <b>as it is, frozen</b> |
| How much is trained | The whole model (about 7B) | Not published | A very small part (about 60 million in saplex-ja; a computed value) |
| Speech used for training | About 60,000–70,000 hours in Japanese (the base Moshi was already pre-trained on about 7 million hours of mainly English speech) | More than 40 million hours (Haru-4B) | About 260 hours of synthetic data (conversations, plus single questions and read sentences) and real speech (400 hours of J-CHAT for distilling the ear; also parts of J-CHAT, Common Voice and ReazonSpeech for listening training and for the user side's utterances). The base Qwen3-Omni was already trained on about 20 million hours of speech for its audio encoder alone |
| Part that produces the voice | The same model also produces the voice | The same model also produces the voice | A separate model (the talker) voices the text, seeing only the text |
| How the user's voice is heard | The voice itself goes into the model | The voice itself goes into the model | It goes into the thinker, but not into the talker |

The last row also leads to a weakness. The saplex-ja talker never hears the user's voice. It only voices the text output by the thinker at the set timing. By its structure, it cannot do things like change its tone of voice to match the other person's mood.

## 3.2 fdb-ja: we built a Japanese full-duplex benchmark and compared

To compare, we built a Japanese full-duplex benchmark, <b>fdb-ja</b>. It follows the English Full-Duplex-Bench. Turn-taking and hesitation follow v1; interruption (whether the model stops) and backchannels follow "user interruption" and "user backchannel" in v1.5; we added question answering ourselves.

- <b>Composition</b>: 150 items each for turn-taking, hesitation, interruption, backchannel and question answering (QA), plus 50 dialogues of 4 questions in a row (multi-turn QA).
- <b>What the QA items are</b>: questions about facts that do not change, which can be answered briefly. Gemma 4 wrote them, and we kept only those that Gemma itself answered correctly. Multi-turn QA asks 4 questions in a row on one topic, and from the 2nd question on, it refers back to the previous question with words like 「それ」 ("that") and 「その人」 ("that person"). The "fact test" in 2.3 checks whether the model can use numbers and names the user said; it is a different thing.
- <b>What we compared</b>: of the models in the table in 2.1, we did not compare J-Moshi (the non-ext version) and aunvox-duplex-ja this time.
- <b>Voices</b>: 20 synthetic voices (Irodori-TTS-v5-Small). No real person's voice is used.
- <b>Scoring</b>: speech segment detection (Silero VAD), speech recognition (Qwen3-ASR) and string matching. No LLM-based scoring is used.
- <b>Rules for fairness</b>: before running any system, we fixed the items and the scoring method. We did not tune our model by looking at fdb-ja. We did not use it for decisions during development either.
- <b>Checking the scorer</b>: we scored 2 fake systems, "always silent" and "always talking", and checked that they got the values we had set in advance before reading any other numbers.

We did not use our own dev evaluation sets to compare with other models. They are built the same way as our training data, so they would favour us.

The results are as follows. Shares are in %, latency is the median (seconds). A "turn" is the speaker's turn to talk.

| System | Took the turn | Latency to take it | Started speaking during a hesitation (lower is better) | Stopped within 2 seconds of an interruption | Kept talking through a backchannel | QA correct | Multi-turn QA correct | Dialogues with all 4 correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| saplex-ja (smart mode) | 100.0 | 0.79 | 40.0 | 86.2 | 44.4 | 33.3 | 17.0 | 0.0 |
| saplex-ja (fast mode) | 100.0 | 0.77 | 25.3 | 88.0 | 41.4 | 32.7 | 18.0 | 0.0 |
| LLM-jp-Moshi-v1 | 88.7 | 1.95 | 0.0 | 57.3 | 75.0 | 0.7 | 1.0 | 0.0 |
| J-Moshi-ext (non-commercial) | 48.7 | 0.56 | 10.0 | 73.2 | 60.0 | 2.7 | 0.0 | 0.0 |
| Haru-4B | 98.7 | 0.28 | 40.0 | 34.6 | 86.7 | 6.7 | 7.5 | 0.0 |
| Haru-122B (preview) | 88.0 | 0.39 | 4.0 | 33.3 | 87.1 | 36.7 | 30.0 | 6.0 |
| GPT-Live-1.1 (OpenAI, cloud) | 98.7 | 1.68 | 0.0 | 67.8 | 91.8 | 62.7 | 63.5 | 22.0 |

Each category has 150 items (multi-turn QA has 50 dialogues, 200 questions), and we computed 95% intervals for the differences (the range of differences that chance variation alone could produce). Roughly, read a difference of up to about 7.5 points as a tie. When fewer items count (such as the overlap categories for J-Moshi-ext, described below), the range for a tie is wider.

## 3.3 What this table means

<b>Where saplex-ja is strong</b>

- <b>When its turn comes, it almost always speaks.</b> In the 150 turn-taking items of fdb-ja, it took the turn in every one (in our own evaluation, which asks 5 questions in a row on real speech, it is 86%; C.3). LLM-jp-Moshi-v1 and Haru-122B are at about 88%, and J-Moshi-ext at about half.
- <b>When interrupted, it stops in most cases.</b> The share that stopped within 2 seconds is 86–88%, higher than any of the other 5 systems we compared. The difference from the next highest, J-Moshi-ext (73.2%), is within the range of a statistical tie (only 56 items could be judged for J-Moshi-ext). The difference from GPT-Live-1.1 (67.8%) is about 19 points, and from the 2 Haru models (about 34%) more than 50 points.
- <b>It replies fairly quickly.</b> With a median just under 0.8 seconds, it starts speaking about 0.9 seconds sooner than GPT-Live-1.1 and about 1.2 seconds sooner than LLM-jp-Moshi-v1. However, the 2 Haru models (0.28 seconds, 0.39 seconds) and J-Moshi-ext (0.56 seconds; the value over the roughly half of the items where it took the turn) are even faster.
- <b>Among Japanese models with public weights, it is near the top for correct answers to questions.</b> Its QA score is 33%, far above the 2 Moshi-family models (1–3%) and Haru-4B (7%), and tied with Haru-122B (37%). However, these models were not built for answering questions (3.4).

<b>Where saplex-ja is weak</b>

- <b>It stops at backchannels.</b> It often stops talking when the user only says 「うん」 ("uh-huh"); the share that kept talking is 41–44%, the lowest of the 7 systems (the difference from J-Moshi-ext is a statistical tie). Haru and GPT-Live-1.1 are at 87–92%.
- <b>It starts speaking during hesitations.</b> It starts speaking in 25–40% of the pauses where the user has gone quiet to think. GPT-Live-1.1 and LLM-jp-Moshi-v1 are at 0%, Haru-122B at 4% (Haru-4B is at 40%, the same as smart mode).
- <b>Its correct-answer rate is far below GPT-Live-1.1.</b> QA is 33% against 63% (about half), and multi-turn is 17% against 64% (about a quarter). In multi-turn, it also loses to Haru-122B (30%).
- <b>It breaks down when asked several questions in a row.</b> In the dialogues of 4 questions in a row, there was not a single dialogue in which it answered all 4 correctly (GPT-Live-1.1 22%, Haru-122B 6%).

In short, saplex-ja reacts strongly to whether there is voice or not: "it stops when the other person's voice overlaps, and speaks when the other person goes quiet". It is strong against interruptions, but we read the results as showing that it is weak at telling a short backchannel from a real interruption, and a hesitation from the end of an utterance. The hesitation part is also the result of a setting we chose on purpose (we chose the setting on the policy that starting to speak early is better than not replying at all).

## 3.4 Caveats about this comparison

- <b>We built the benchmark ourselves.</b> We kept the rules of fixing the items and the scoring in advance and not using it for tuning, but an author's bias can still come in.
- <b>The voices are synthetic.</b> Real human voices, room echo and differences between microphones are not included.
- <b>QA also reflects differences in what the models are for.</b> Haru is described as not reliable as a source of facts and as not following instructions the way an assistant does. The 2 Moshi-family models were finished on dialogue speech such as casual chat.
- <b>GPT-Live-1.1 is a cloud model.</b> Its latency includes the network round trip (median 46.6 milliseconds). It is also designed so that, when instructed, it can hand the thinking over to a text model behind it (GPT-6 Luna this time). Its QA score may include that model's ability (we did not count how many items it actually handed over).
- <b>Haru-122B is a preview version</b>, and we used a version made lighter by coarsening its numbers (quantised, NVFP4 format). Haru-4B's frame is 133 milliseconds.
- <b>J-Moshi-ext's interruption and backchannel numbers are based on only about 55 of the 150 items.</b> In the rest, J-Moshi-ext was silent when the interruption or backchannel began, so they cannot be judged. Its latency, too, is the median over only the 73 items where it took the turn.
- <b>No human listened.</b> "Stopped" and "answered correctly" are all automatic judgements.

---

# 4. 2 modes: fast mode and smart mode

On the demo page you can talk for up to 60 seconds with the on-screen character (Live2D), with subtitles. Before starting a conversation, you choose 1 of 2 modes. You cannot switch in the middle of a conversation.

## 4.1 Fast mode (no head)

Only the thinker speaks. It builds its reply 1 token every 80 milliseconds, while listening. Replies are fast, but it is poor at answering with numbers or names the user said (on questions where the same LLM used turn-based answers 35 of 45, it answers only 12; we have not yet analysed the reason for this gap).

## 4.2 Smart mode (with the head)

In addition to the thinker, the <b>head</b> runs. From here on, we also call the thinker that speaks in real time the "mouth", as the counterpart of the head. This design, which pairs a role that speaks fast with a role that answers slowly but smartly, was inspired by a study called KAME (A.10 covers what is similar and what is different).

The head is not a separate model. It is the same LLM as the mouth, used in its plain state with the trained parts removed, together with the LLM's own ear. There are no extra weights. The core of the trained parts is a technique called <b>LoRA</b>, which changes the behaviour by adding small matrices alongside the LLM's weights without changing them. Removing them gives back the original LLM, so the same LLM can be used in 2 ways, as the "mouth" and as the "head".

The head works turn-based. It listens to the user's speech in chunks (windows) of 8 seconds each (1 utterance can be up to 32 seconds; it also remembers earlier exchanges), and when the user goes quiet, it writes the answer as a short "script" (up to 40 tokens). When the mouth judges that it would find a question hard to answer itself, it outputs a special token meaning "delegate" at the start of its reply, and fills the time with a filler word such as 「えーと」 ("um"). When the script is ready, it is passed to the mouth, which reads it aloud in spoken style.

The delegation token is different from the 17 timing tokens mentioned in 1.2; it reuses a special token that the LLM already has.

```mermaid
sequenceDiagram
    participant U as User
    participant M as Mouth (thinker)
    participant H as Head (same LLM, no trained parts)
    participant T as talker
    U->>M: speaks a question (arrives every 80 ms)
    U->>H: hears the same speech in windows of 8 seconds each
    Note over H: starts writing the script when the user goes quiet
    Note over M: outputs the delegation token at the start of its reply
    M->>T: filler word
    T->>U: "えーと" ("um")
    H->>M: script (up to 40 tokens)
    M->>T: reads the script in spoken style
    T->>U: voice of the answer
```

The head's computation proceeds little by little on the same GPU, in the time left after the mouth has finished processing 1 frame (80 milliseconds). Even with the head running, the mouth's processing almost always finished within 55–57 milliseconds (details in A.1).

For smart mode, we retrained only the mouth's LoRA. We taught it "when to delegate" and "how to read the script it is given" with 1,000 updates on 25,503 examples (10,374 of them with delegation).

## 4.3 What gets better and what gets worse

|  | Fast mode | Smart mode |
| --- | --- | --- |
| Fact test (sealed set, real speech, 45 questions) | 12 | 24 |
| Fact test (the 60 synthetic-speech questions of the dev set used to compare smart mode) | 35 | 41 (the difference is not statistically significant) |
| fdb-ja: QA correct | 32.7% | 33.3% |
| fdb-ja: multi-turn QA correct | 18.0% | 17.0% |
| Share of turns replied to in multi-turn (sealed set, real speech) | 86.0% | 90.5% (the difference is within the margin of error; excluding failures caused by the scoring method, 95.6% and 94.8%) |
| Latency to reply (sealed set, synthetic speech, median) | 0.72 seconds | 0.72 seconds (0.80 seconds counting only the delegated utterances in multi-turn conversations; about 0.08 seconds slower when the same questions are compared on the dev set) |
| Share stopped when interrupted (sealed synthetic speech / sealed Open JTalk voice / dev. Open JTalk is a different speech synthesiser; C.2) | 81.7% / 80.0% / 70.0% | 75.0% / 83.3% / 71.7% (all differences are within the margin of error) |
| Time to stop when interrupted (sealed set, synthetic speech, median) | 0.96 seconds | 1.36 seconds (0.48 seconds slower when compared on the items where both stopped) |
| fdb-ja: started speaking during a hesitation | 25.3% | 40.0% |
| Numbers or names copied wrongly | — | 6 of 30 cases (the script was right, but it did not come out right in the mouth's speech) |
| Upper limit on the wait for the GPU to start (demo setting; D.5) | 180 seconds | 240 seconds |

The latency of 0.72 seconds is the value on the synthetic speech of our own sealed set (on the real-speech sealed set, fast mode is 0.56 seconds and smart mode 0.64 seconds). The 0.77 and 0.79 seconds of fdb-ja come from different items and a different way of measuring, so they cannot be compared directly.

The effect of smart mode differs by set. On the real-speech sealed set, correct answers to facts doubled from 12 to 24. But on the synthetic-speech dev set the difference is not significant, and in fdb-ja's QA the 2 modes show no difference. We have not yet looked into why the effect differs by set.

Some things get worse. On the synthetic-speech sealed set, the time from being interrupted to stopping became 0.48 seconds longer (the other 2 sets show no difference). An analysis on the dev set found that, when interrupted after delegating, the mouth kept reading the script it already had, and in about 6 of 60 items it missed a stop that should have been in time. In fdb-ja, the share of starting to speak during a hesitation is also 15 points worse.

For reference, the same LLM used as it is, turn-based, answers 35 of the same 45 questions. Smart mode reaches 69% of that. The target was 80%, so it is not met. The gap is 5 questions on numbers, 2 on times and 4 on names. There are 2 known limitations: the script is not read to the end (on the dev set, only 37–48% of delegated utterances are read to the end), and numbers and names are copied wrongly (6 of 30 cases). However, we have not analysed which of the 11 missing questions comes from which cause.

For the release, we provide both modes and let the user choose. The author decided to also release smart mode as an option, whatever the result, before reading the result of smart mode on the sealed set. The targets not met in the table above were found after that.

---

# 5. Known problems, their causes, and what we want to try next

From here on are the points that do not work well yet. They are listed in the order in which they bothered us when we actually talked to the model.

For each, we write "how much it would cost to try again" and "whether what is missing is budget or data". The costs are <b>estimates</b> that take the actual cost of the same work from the records of this project's spending.

## 5.1 Misreading kanji (especially numbers and names)

<b>Symptom (impression).</b> This is what bothers us most when talking with it. It misreads numbers with counters, people's names and place names.

<b>Numbers.</b> We measure how accurately the talker reads with the "kana character error rate": the talker's voice is put through speech recognition, converted to kana, and compared with the correct text.

| Target | Kana character error rate |
| --- | --- |
| Ordinary dialogue sentences | 7.98% |
| Sentences made to cover the kanji (below, "kanji-coverage sentences"; used as a proxy for the reading of dates, counters and names) | 26.2% |
| (Reference) The same ordinary dialogue sentences read by the reference speech synthesiser (audio that passed the quality check) | 0.7–3.9% |

Ordinary sentences just reached the pass line (8%), but on kanji-coverage sentences it gets 1 in 4 characters wrong. Moreover, this measure misses some errors. For example, if the talker reads 「一日（ついたち）」 ("the 1st of the month", read tsuitachi) as 「いちにち」 (ichinichi, "one day"), but speech recognition writes 「一日」, converting it to kana turns it back into the correct reading, and it is not counted as an error. The real figure may be worse.

<b>Cause (our inference).</b> We have not confirmed it, but we think the following 2 factors combine.

1. <b>No one teaches the talker the readings.</b> An ordinary speech synthesiser uses a dictionary to turn kanji into kana before voicing them. The saplex-ja talker directly receives the tokens of mixed kanji and kana output by the thinker, and has no choice but to learn the readings by itself from the audio in the training data. The training data is synthetic speech only (19,094 items, 239 hours of data).
2. <b>The reference synthetic speech itself misreads numbers and names.</b> When we examined the speech synthesiser that made the training data (Qwen3-TTS), the kana character error rate on sentences with numbers was 23.7%, the worst of all sentence types. Names were 16.3%. Giving the readings in hiragana brought names down to 3.0%, but numbers only down to 19.2% (for numbers, this includes measurement errors caused by speech recognition writing them as digits). We used only audio that passed the quality check (kana character error rate of 10% or less) in the training data, but this check can also miss misreadings for the same reason as above.

There was 1 more hypothesis: "maybe the talker does not look far enough ahead". The reading of Japanese kanji is often decided by the characters that follow (「一」 ("one") is read differently depending on whether 「日」, 「本」 or 「人」 follows), and the talker can only see 3 frames (240 milliseconds) ahead. But a test that extended the look-ahead did not help (below), so we cannot say this is the main cause.

In addition, <b>we have no means of checking whether a reading is right.</b> When making the data, we asked an LLM (Gemma) for the readings of numbers and names and checked them against the readings in a dictionary (UniDic), but the two agreed in only 133 of 198 places. There is no automatic way to decide which is right, and in the end we judge by "synthesise it, recognise it, and see whether the kana match".

<b>What we tried.</b> Passing the readings to the speech synthesiser in hiragana. Writing 15,000 kanji-coverage sentences and adding the 12,000 that passed the check. Extending the look-ahead to 4 and 5 frames (4 improved ordinary sentences by 1.0 point and made kanji-coverage sentences 3.7 points worse; 5 could not be trained). Training for 10,000 more steps (kanji-coverage sentences 35.8% → 26.2%).

<b>What we want to try next.</b>

- Greatly increase the number of sentences focused on numbers, counters and names, after checking their readings.
- Make the thinker write difficult words in kana (move the reading problem to the thinker, the side that knows more).
- Make part of the talker's frozen layers trainable.

<b>Cost and data.</b> One attempt is about 12–15 dollars to add 15,000 sentences, 14–21 dollars to train the talker and 30–65 dollars to evaluate, <b>about 60–100 dollars</b> in total. The budget is enough. <b>What is missing is a means of checking the readings.</b> A speech recogniser that transcribes in kana, or a reading dictionary with clear terms of use, would let us guarantee the quality of the data automatically. This time, among the tools whose terms of use we could confirm, there was no such tool.

## 5.2 A robotic voice

<b>Symptom (impression).</b> The voice is flat and sounds like a machine reading aloud. Compared side by side with LLM-jp-Moshi-v1, which we started from, it felt quite robotic.

<b>Numbers.</b> None. We never measured the naturalness of the voice, the intonation (pitch accent) or speaker similarity. The plan included listening by a human, but so as not to stop development we decided to replace human listening judgements with automatic measures, and went ahead (we kept a list of what should be listened to). This is a large hole in the evaluation.

<b>Cause (our inference).</b> Since we did not measure it, what follows is inferred from how the system works.

1. <b>The reference is a single synthetic voice.</b> The talker's training data is 1 voice made by speech synthesis. We made it from the description "a woman in her 30s, a calm and bright voice, polite and clear, a little slow". The speaking rate is also fixed at 7.0–7.5 morae per second (for a design reason: a constant rate makes the timing of pauses easier to learn). The talker is trained to imitate this read-aloud-style voice.
2. <b>It overwrites the strengths of the starting point.</b> LLM-jp-Moshi-v1 is a model that learned its voice from tens of thousands of hours of real dialogue speech. For the saplex-ja talker, we froze its 32 layers and used LoRA to change it so that it "reads this text in this voice". In effect, a natural conversational voice was overwritten with a read-aloud voice.
3. <b>The talker does not hear the other person's voice.</b> As written in 3.1, the user's voice does not go into the talker. It cannot produce intonation that matches the other person.
4. <b>It has no freedom over timing.</b> The thinker decides which word to say in which frame. The talker only produces voice in time with the set timing.

<b>Why a single synthetic voice.</b> From the start, we had decided to make the agent's voice from a description, with a speech synthesiser whose terms of use we could confirm (Qwen3-TTS). Later, at the stage where recordings of real people's conversations were used for training, we also set the rule "do not train the talker on real people's voices". This is because the talker imitates the voice it is trained on. We do not want to release a model that imitates someone's voice without their consent.

<b>What we tried.</b> Nothing.

<b>What we want to try next.</b>

- Remake the agent's voice with a more expressive speech synthesiser. Also stop fixing the speaking rate.
- Use recordings of voice actors or speakers offered on terms that allow training and release.

<b>Cost and data.</b> Remaking the agent-side audio costs about 70–250 dollars (this time, the whole synthetic dataset, text and audio on both sides together, was about 230 dollars). Training the talker is about 21 dollars. However, what the thinker learns, "which word to say in which frame", is built from the timing of the agent's audio, so changing the voice or the rate also means redoing the thinker's data and training (about 180 dollars). Together this is <b>about 270–450 dollars per attempt</b>. Remaking smart mode as well adds the data and training for the head (about 58 dollars). <b>What is missing is data and terms of use rather than money.</b> We need natural Japanese voices that may be used to train a model that will be released.

## 5.3 No persona and no "cute voice"

<b>Symptom (impression).</b> It has no personality as a character. The voice is just 1 voice, a calm adult woman, and the speech style is only polite answers in the desu/masu form.

<b>Cause.</b> We built it that way. The voice is the 1 voice from the description above, and the persona was only a short text with a provisional name and a polite speech style. The demo screen shows a character, but the voice and the way of speaking were not made to match that character.

<b>What we tried.</b> Nothing.

<b>What we want to try next.</b> Decide on a character, rewrite the voice description and the persona, and remake the agent's audio and the talker. Voices are limited to synthetic voices, so the "cute voice" will also be made from a description.

<b>Cost and data.</b> The work is the same as in 5.2; done together, it is 1 attempt. Or, to make it speak naturally, data of cute human voices may also be needed.

## 5.4 It sometimes does not stop when interrupted

<b>Numbers.</b> In our own evaluation, the share that stopped when interrupted was 80–82% on the sealed set and 70% on the dev set. The target is 90%. On fdb-ja it is 86–88%, the highest of those compared, but 1 time in 7 or 8 it does not stop.

<b>Cause.</b>

- Whether it stops is <b>behaviour learned in training</b>. There is no rule such as "stop when the user's voice overlaps". For the release model, we chose not to fix behaviour with rules at the output stage (in our view, a rule would also stop for coughs and backchannels, and fixing one situation breaks another).
- Part of the number comes from <b>how it is measured</b>. Items where the reply was too short to leave room for an interruption are also counted as "did not stop". On the dev set, it stopped in 42 of the 46 items (91%) where an interruption actually happened.
- In smart mode, it sometimes <b>keeps reading the script it already has</b> (see 4.3).

<b>What we tried.</b> A correction that makes the start-of-speech signal easier to choose (no effect), shortening the overlaps in the training data (0.88–1.36 seconds → 0.3–0.8 seconds), changes to other settings (worse instead).

<b>What we want to try next.</b> Add more interruption data from real-speech users. In smart mode, teach the mouth to throw away the script when it is interrupted.

<b>Cost and data.</b> For fast mode alone, interruption data is about 25 dollars, training about 16 dollars and evaluation 40–80 dollars, <b>about 80–120 dollars per attempt</b>. Fixing smart mode as well adds about 58 dollars of data and training for the head, <b>about 140–180 dollars</b>. The budget is enough. The data can be synthesised, but <b>2-channel Japanese conversation data that contains real interruptions</b> would let us teach more natural situations.

## 5.5 It stops at backchannels

<b>Numbers.</b> On fdb-ja, the share that kept talking after the user's backchannel was 41–44%. Haru and GPT-Live-1.1 are at 87–92%. In our own evaluation (dev set) it is 65%, above the target of 50%. fdb-ja gives the harsher result.

<b>Cause (our inference).</b> We have not looked into the cause yet. In the training data of the final model, we put a user backchannel in 30% of the replies of 3 seconds or longer (we did not count how many times). Interruptions appear 13,600 times and 10,420 times in the data of 2 stages. We think the model learned "stop when voices overlap" strongly and did not learn "keep going if it is a backchannel" well enough.

<b>What we tried.</b> Putting pairs that start the same but mean different things, such as 「うん」 ("uh-huh", a backchannel) and 「うん、待って」 ("uh, wait", an interruption), into the training data. For real-speech users, using real backchannels by the same speaker.

<b>What we want to try next.</b> Add more backchannels in the middle of replies, and rethink their ratio to interruptions.

<b>Cost and data.</b> Data 20–50 dollars, training 7–16 dollars (only the backchannel stage, or from the interruption stage), evaluation 40–80 dollars, <b>about 70–150 dollars per attempt</b>. The budget is enough. Here too, <b>conversation data with real backchannels</b> would help.

## 5.6 It starts speaking during hesitations

<b>Numbers.</b> 35% in our own evaluation (dev set) (target: 30% or less), and 25–40% on fdb-ja.

<b>Cause (our inference).</b> Part of it is a design decision. During development we set the policy "when in doubt, speak. Not replying is worse than starting to speak early. If it is too early, the user talks over it and it stops", and gave priority to replying in multi-turn conversations. We think this number is the price of that. On the data side, user utterances with hesitations made up 13% of the data of the conversation stage (about half of them natural hesitations in real speech). The effect of smart mode differs between fdb-ja and our own evaluation (C.4).

<b>What we tried.</b> Changing the distribution of the length of the gap before replying, changing the share of hesitations inserted, removing the correction that makes the start-of-speech signal easier to choose (with the correction, it got as bad as 60%).

<b>What we want to try next.</b> Add more utterances from real-speech users that contain natural hesitations.

<b>Cost and data.</b> The conversation stage is rebuilt from the data up, so it is <b>about 180–300 dollars per attempt</b>. <b>What is missing is data</b>: real conversational speech that contains natural hesitations, and its labels.

## 5.7 It often gets facts wrong

<b>Numbers.</b> On fdb-ja, QA correct is 33% and multi-turn 17%. Even smart mode stays at 69% of the same LLM used turn-based (see 4.3).

<b>Cause (our inference).</b> We have not analysed why fast mode falls far short of the same LLM used turn-based. Smart mode has known limitations: the script is not read to the end, short scripts of 1–3 tokens are almost absent from the training data, and numbers and names are copied wrongly. But we have not analysed how much of the gap these explain.

<b>What we tried.</b> Corrections toward more delegation and toward less delegation (neither increased correct answers), a fallback mechanism for when the script is late (no effect).

<b>What we want to try next.</b> Add more short scripts, and scripts that contain numbers and names, to the head's data.

<b>Cost and data.</b> About 51 dollars of data for the head, about 6.5 dollars of training and 20–80 dollars of evaluation, <b>about 80–140 dollars per attempt</b>. The budget is enough, and the data can be synthesised.

## 5.8 Other targets not met

There are 3 more points where the evaluation did not reach the target, or where the model got worse than the first model. We have not estimated the cost of any of them. Only for the 3rd (the effect of the scoring method) did we look into the cause.

- <b>It starts speaking in the middle of a long utterance.</b> In an evaluation where the user keeps talking for 20–40 seconds (dev set), the final model took the turn in the middle in 75% of the items on the 2 synthetic-speech sets and in 88% on the set built like the training data (the first model: 35%, 15% and 68% respectively). We want to check this together with the attempt to rework the backchannel data (5.5).
- <b>Where it places backchannels.</b> The share of the agent's backchannels that came right after a clause boundary was 76.5% and 84.4% on the sealed set, short of the 90% target.
- <b>When asked several questions in a row on real speech.</b> In the evaluation that asks 5 questions in a row on real speech, the share of turns replied to was 86.0% overall and 77.5% on the lowest turn (target: 90% on every turn). Most of the failures came from the scoring method (C.3).

## 5.9 Summary: a budget problem or a data problem?

| Problem | Guide per attempt | What is missing |
| --- | --- | --- |
| Misreading kanji | 60–100 dollars | A means of checking readings (a recogniser that writes in kana, a reading dictionary with clear terms) |
| Robotic voice | 270–510 dollars | Natural Japanese voices, and terms of use, that can be used to train a released model |
| Persona, cute voice | Same work as above | A decision on the character |
| Does not stop when interrupted | 80–180 dollars | The budget is enough. 2-channel conversations with real interruptions would help |
| Stops at backchannels | 70–150 dollars | The budget is enough. Conversations with real backchannels would help |
| Starts speaking during hesitations | 180–300 dollars | Conversations with natural hesitations, and labels |
| Wrong facts | 80–140 dollars | The budget is enough. The data can be synthesised |

The 3 items of 5.8 are not in the table because we have not estimated their costs. The upper end of 510 dollars in the voice row is for the case where smart mode is also remade.

Of the 7, 3 (interruptions, backchannels, wrong facts) can have their next attempt with budget alone. The rest first need one of the following: a tool for checking readings, natural voices we may use, conversation data with hesitations, or a decision on the character. The 2 that bother us most (readings and voice) cannot be solved with money alone.

---

# 6. Costs

## 6.1 Cloud costs of development

All spending was within the 1 month of December 2026.

| Item | Amount |
| --- | --- |
| GPUs and other computing resources (Modal development workspace; Modal is a cloud service that rents GPUs by the second) | 1,894.24 dollars |
| Fees for GPT-Live-1.1 used for comparison (OpenAI) | About 13.16 dollars |
| <b>Total</b> | <b>About 1,907 dollars</b> |

Some things are not in this total: the cost of the demo workspace (there is a little test use), Cloudflare, the database that manages the demo's budget, and the fees for the coding agent to which we delegated the implementation.

The monthly cap was 840 dollars at first and, from December 10, 2,000 dollars together with other work. The breakdown of Modal's 1,894.24 dollars is as follows.

| Stage | Amount (dollars) |
| --- | --- |
| Verification, talker prototype, first data (single questions, kanji-coverage sentences, prototype dialogues) | About 98 |
| The first model (training in stages, the final talker, the base of the demo) | About 573 |
| Replan: evaluation sets and baseline measurements | 123.57 |
| Replan: the new ear | 170.01 |
| Replan: retraining with real speech mixed in, and checks before release | 611.38 |
| Replan: the head and the release judgement | 190.35 |
| fdb-ja (building the benchmark and running and scoring 7 systems) | 118.16 |
| Integration check with the demo screen | 6.97 |
| Difference not assigned to any line of the records | About 3 |
| <b>Total</b> | <b>1,894.24</b> |

The most expensive pieces of work were the following.

- Trying designs for hesitations and reply gaps, and comparing ears, with shortened training runs: 260 dollars
- Later-stage training of the first model, and trial and error on the ear: 209 dollars
- Final training and the checks at each of its stages: 143 dollars (the training we adopted was about 52 dollars; the rest is checks and evaluations at each stage, trial runs, and 1 training run we did not adopt)
- Mass production of conversation data: 132 dollars
- Building the data with real speech mixed in: 123 dollars
- Release judgement: 81 dollars

The GPUs used were mainly H200 for training and inference, and L4 for speech synthesis and speech recognition. With the price of a configuration that includes CPU and memory, the H200 was 6.39 dollars per hour (the list price of the GPU alone is about 4.99 dollars) and the L4 1.06 dollars per hour.

## 6.2 How much it would cost to redo it now without trial and error

This is an estimate for running only the steps we finally adopted, once each, with the code we release. We took the actual amounts of the work on the final path from the records of this project's spending and added them up. It assumes no failed jobs and the same prices as this month. Each line still includes the trial runs and rebuilds of that work, so the estimate is on the high side.

| Step | Estimate (dollars) |
| --- | --- |
| Synthetic conversation data (voice design, single questions, kanji-coverage sentences, dialogues, interruptions, backchannels) | 228 |
| Question data for training the ear | 72 |
| Preparing real speech, and the training data for the conversation stage | 166 |
| Data for the head | 51 |
| Training the talker | 21 |
| Training the ear (distillation, and training for listening and answering) | 12 |
| Training the thinker (from timing of pauses to backchannels) | 52 |
| Training for the head | 6 |
| <b>Subtotal for data and training</b> | <b>About 610</b> |
| Building the evaluation sets, evaluating candidates, release judgement, checking the inference engine | 161 |
| <b>Total including evaluation</b> | <b>About 770</b> |
| (Optional) Checks at the end of each training stage | 59 |

So it is <b>about 610–830 dollars</b> (about 770 dollars including evaluation). Of the 1,894 dollars actually spent, about 40% went to the final path; the rest was trial and error (comparing ears, comparing hesitation designs, the first model, baseline measurements) and fdb-ja.

What stands out is that <b>the training itself is about 90 dollars</b>, and most of the cost is making the data (about 520 dollars). Looking only at the final steps, we got a result close to the paper's claim that "training takes only about 30 GPU hours", in Japanese too. The heavy part was synthesising the training data from scratch.

Some things are not in this estimate: the running cost of the public demo, the time spent waiting for data with a download limit (Common Voice allows up to 7 downloads a day), and people's working time. The trained weights are released on Hugging Face, so if you only want to run the model you do not need to repeat these steps (running it needs an H200-class GPU with more than 80 GB of memory).

## 6.3 The limits of the public demo, and why they are needed

The demo uses 1 whole H200 GPU for each conversation. The demo's server is placed in a specified region, so the price, including that surcharge (1.75 times) and CPU and memory, is 11.19 dollars per hour. Without any limit, just leaving it on for 2 hours would cost more than 20 dollars. To keep it public as an individual, limits are needed.

| Limit | Value | Reason |
| --- | --- | --- |
| Monthly budget | 100 dollars | An amount an individual can keep paying |
| Daily budget | 60 minutes of GPU (11.19 dollars) | To cap the amount that can be used in 1 day (if every day uses the full limit, the monthly budget runs out in about 9 days) |
| Per person | Up to 2 times a day (the date is in Coordinated Universal Time and changes at 9 a.m. Japan time) | So that many people can try it |
| Per conversation | Up to 60 seconds. Ends if the user is silent for 20 seconds | To keep down the cost per conversation |
| People who can talk at the same time | 1 (queue of up to 5) | 1 GPU serves 1 conversation |
| Gateway | Only when it is open | The operator opens and closes it |

The cost of 1 conversation is 1.3–1.5 dollars when starting from a stopped GPU, and about 0.8 dollars when coming in right after while it is still running. With the daily budget, people can talk about 7 times if the GPU starts from a stopped state every time, and about 12 times if it is used back to back (5 times even in the worst case). If every day uses the full daily limit, the monthly budget is reached in about 9 days.

The 100 dollars a month is a cap on GPU use. Costs such as the gateway server come on top of it (D.3).

The budget ledger (D.3) counts, for every conversation, the 180 seconds until the GPU stops afterwards (and 20 seconds of cleanup), even for a conversation that comes in right after while the GPU is running, so it treats 1 conversation as about 0.8 dollars. The 60-second conversation itself is about 0.19 dollars. In the actual bill, when it is used back to back, only the last conversation's idle wait counts, so even 12 conversations in a row keep the GPU running for only about 19 minutes.

This is not a scale at which many people can try it for long. We can still keep it public because we built it so that the GPU costs nothing while it is not in use, and what is used always stays within the cap. Deep dive D (Operations) explains how.

---

# 7. Licenses

| Item | License | Notes |
| --- | --- | --- |
| saplex-ja code | Apache-2.0 |  |
| saplex-ja weights | <b>Apache-2.0 (with a notice)</b> | Released on Hugging Face. Some of the training data has non-commercial or purpose-limited terms. Check the terms of the data in this table and use the weights at your own responsibility |
| Qwen3-Omni-30B-A3B-Instruct (base LLM) | Apache-2.0 |  |
| Qwen3-TTS, Qwen3-ASR, Qwen3-ForcedAligner | Apache-2.0 | Used for data synthesis, checks and evaluation |
| Gemma 4 (31B) | Apache-2.0 | Used for the user-side text of conversations, the fdb-ja questions and checking readings |
| LLM-jp-Moshi-v1 (starting point of the talker) | Apache-2.0 |  |
| Mimi (audio codec) weights | CC BY 4.0 |  |
| Inference code of the paper's authors | Apache-2.0 | The license of the English weights is not yet decided, so we used them neither as initial values nor for distribution |
| Common Voice Japanese | CC0 | We keep the conditions of not identifying speakers and not redistributing |
| ReazonSpeech (medium) | CDLA-Sharing-1.0 | Use limited to Article 30-4 of the Copyright Act (information analysis) |
| J-CHAT | CC BY-NC 4.0 | Use limited to Article 30-4. No commercial use |

There are 2 important points.

- <b>We use J-CHAT and ReazonSpeech to train the ear.</b> J-CHAT does not allow commercial use. So this demo is run non-commercially. The weights are released on Hugging Face, but these datasets have their own terms. Check the list of training data and use the weights at your own responsibility.
- <b>There is also data we did not use.</b> Some large speech datasets had terms of use with clauses that bind even the user's organisation. So we did not use them.

The licenses of the models used for comparison are CC BY-NC 4.0 for J-Moshi-ext (used here only for non-commercial evaluation) and Apache-2.0 for Haru-4B and Haru-122B. Irodori-TTS-v5-Small, used for the fdb-ja voices, is MIT, with an additional ethical restriction that forbids imitating real people's voices (in fdb-ja we used only voices made from descriptions). For GPT-Live-1.1, we use the API under OpenAI's terms of use.

The character on the demo screen uses Live2D. The Live2D software and assets each come with their own licenses and the conditions of their rights holders.

Note that we are not legal experts. What is written here is how we chose to operate after reading each license.

---

# 8. What we will do next

There are 2 directions: rethinking how the base is built, and fixing what can be fixed within the current design.

<b>Rethinking the base: extending D2.</b> The goal is a full-duplex model that answers facts without relying on the head, has a natural voice, and still keeps its timing. D2 is reported to keep much of a turn-based LLM's intelligence when it goes full duplex, but to be weak at handling hesitations. The current design tends the other way (it handles hesitations better than D2's numbers, though it does not meet our target; A.13). So we plan to proceed in this order.

- <b>First, check cheaply.</b> Listen to the Japanese of Qwen3-Omni's own talker. Also run a small trial with a larger LoRA in the current design, to see whether fast mode gets more facts right and whether turn-taking holds up.
- <b>Implement D2's stage 2 in Japanese.</b> Rearrange turn-based Japanese dialogues onto 1 timeline and train full-duplex conversation. The pipeline that synthesises conversations and the evaluation should be usable as they are.
- <b>Bring in the good parts of this paper.</b> Add the 17 timing tokens, data with timing attached per bunsetsu, and data for hesitations, interruptions and backchannels to D2's training. The aim is to make up for D2's weakness with hesitations.
- <b>If the head is still needed, change how the answer is passed.</b> Try passing the answer over a dedicated stream, as KAME does. Because the answer can be replaced partway, we think this will help with reading an old script on after being interrupted.

<b>Fixes within the current design.</b> Changing the base may also change the talker, so how 1–3 below are done may change.

1. <b>Reduce misreadings.</b> Add data focused on numbers, counters and names, after checking their readings, and retrain the talker. Also try having the thinker write difficult words in kana.
2. <b>Make the voice natural.</b> Rethink how the agent's voice is made. Finding natural voices we may use comes first.
3. <b>Persona and a cute voice.</b> Decide on a character, and rewrite the voice description and the persona. This is the same work as remaking the voice, so we will do it together with 2.
4. <b>Telling backchannels from interruptions.</b> Add more data with backchannels in the middle of replies. In smart mode, teach it to throw away the script when interrupted.
5. <b>An English version.</b> Most of the code does not depend on the language. However, each choice we made for the Japanese version, attaching timing to words instead of bunsetsu, preparing an English talker, and synthesising English conversations and voices, needs a choice for the English version. We expect the cost to be about the same as the table in 6.2 (an estimate).
6. <b>Evaluation by human listening.</b> This was the biggest hole this time. Some parts of naturalness and correct reading cannot be known without a human listening.
7. <b>Faster start-up.</b> We confirmed in a test environment that a method that saves and restores the whole state of the GPU's memory cuts start-up from 122 seconds to 42–49 seconds. We have not tried it in the live demo yet.

---

<callout icon="🔎" color="gray_bg">
<b>From here on are the deep dives.</b> For interested readers, we describe the mechanism, the data, the evaluation and the operations in detail, in that order. The first half alone is enough to understand the whole.
</callout>

# Deep dive A: Mechanism (deciding every 80 milliseconds whether to speak or stay silent)

## A.1 What happens within 1 frame

Every 80 milliseconds, saplex-ja goes once round the following loop. One round is called a <b>step</b>.

```mermaid
flowchart TB
    A["① 80 ms of microphone sound (1,920 samples) arrives"] --> B["② The ear turns that sound into 1 vector"]
    B --> C["③ The thinker reads the sound vector and<br/>the token it output just before,<br/>combined into 1"]
    C --> D["④ The state machine narrows down the tokens allowed now"]
    D --> E["⑤ The thinker chooses 1 token"]
    E --> F["⑥ The talker looks at the tokens received so far and<br/>outputs the 8 voice codes for the token from 3 frames earlier"]
    F --> G["⑦ The Mimi decoder turns the codes into 80 ms of waveform"]
    G --> H["⑧ To the speaker"]
    E -->|"becomes the input of the next frame"| C
```

If this round does not finish within 80 milliseconds, the sound falls behind. In our measurements, even with the smart-mode head running, the steps finished within 55–57 milliseconds, excluding the slowest 1% (a few steps went over 80 milliseconds; the longest was 112 milliseconds). The ear's processing takes about 3 milliseconds of that.

## A.2 The 17 timing tokens

Besides ordinary "pieces of words", the tokens the thinker outputs include 17 that express timing. We use the paper's design as it is.

| Token | Meaning |
| --- | --- |
| <code>PAD</code> | Stay silent |
| <code>SE</code> | Start speaking (start of an utterance) |
| <code>EPAD</code> | A boundary meaning that a group of words starts from the next frame. Inserted automatically after <code>SE</code> or a pause |
| <code>pause_0</code> to <code>pause_12</code> (13 tokens) | How far ahead to place the next group of words. <code>pause_0</code> leaves only this token's own 1 frame empty. <code>pause_m</code> (m is 1–12) leaves m+1 frames empty, counting this token itself (the remaining frames are filled with automatic <code>PAD</code> and a final <code>EPAD</code>) |
| <code>SS</code> | Finish speaking, or yield to the other person |

While silent, the thinker chooses in every frame either "<code>PAD</code> (stay silent for now)" or "<code>SE</code> (start speaking)". <b>The decision "speak or stay silent" is this choice between 2 options every 80 milliseconds.</b> There is no separate part that detects the end of the user's speech. The LLM itself decides, looking at how the user's voice sounds and at the flow of the conversation so far.

## A.3 State machine: narrowing down the tokens allowed

To prevent nonsensical sequences (for example, outputting words without having started to speak), a small <b>state machine</b> (a mechanism that decides what can be done next according to the current state) allows only the tokens that may be output.

```mermaid
stateDiagram-v2
    state "Silence (listening)" as SILENCE
    state "Onset" as ONSET
    state "Speaking" as SPEECH
    state "Pause" as QUEUE
    [*] --> SILENCE
    SILENCE --> SILENCE: PAD
    SILENCE --> ONSET: SE
    ONSET --> SPEECH: EPAD (automatic)
    SPEECH --> SPEECH: a word piece, or pause_0
    SPEECH --> QUEUE: pause_1 to pause_12
    QUEUE --> QUEUE: PAD (automatic)
    QUEUE --> SPEECH: EPAD (automatic)
    SPEECH --> SILENCE: SS
```

- In the <b>silence</b> state, only <code>PAD</code> and <code>SE</code> can be chosen.
- While <b>speaking</b>, word pieces, <code>pause</code> and <code>SS</code> can be chosen.
- In the transitions marked "automatic", the model chooses nothing. A fixed token is inserted.
- <code>pause_0</code> leaves only that 1 frame empty. From the next frame, word pieces can be placed again.

## A.4 Example: 1 exchange, frame by frame

Here, frame by frame, is a scene in which the user asks 「明日の天気は？」 ("What's the weather tomorrow?") and the agent answers 「明日は晴れです」 ("Tomorrow will be sunny"). The way tokens are split and the number of frames are simplified for the explanation.

| Frame | User's sound | Token the thinker outputs | State |
| --- | --- | --- | --- |
| 1–12 | Saying 「明日の天気は？」 ("What's the weather tomorrow?") | <code>PAD</code> 12 times | Silence (listening) |
| 13–15 | Finished speaking, quiet | <code>PAD</code>, <code>PAD</code>, <code>PAD</code> | Silence (still waiting) |
| 16 | Quiet | <code>SE</code> | Onset |
| 17 | Quiet | <code>EPAD</code> (automatic) | To speaking |
| 18 | Quiet | 「明日」 ("tomorrow") | Speaking |
| 19 | Quiet | 「は」 (topic particle) | Speaking |
| 20 | Quiet | <code>pause_4</code> | To pause |
| 21–23 | Quiet | <code>PAD</code> (automatic) 3 times | Pause |
| 24 | Quiet | <code>EPAD</code> (automatic) | To speaking |
| 25 | Quiet | 「晴れ」 ("sunny") | Speaking |
| 26 | Quiet | 「です」 ("is") | Speaking |
| 27 | Quiet | <code>SS</code> | Back to silence |

In frames 13–15, the model waits, thinking "the user may still go on". The moment it chooses <code>SE</code> in frame 16 is the decision to start speaking. If the user had only hesitated with 「えーっと……」 ("umm…"), continuing to choose <code>PAD</code> here would be the right answer.

Note also the <code>pause_4</code> in frame 20. After this token, 3 automatic <code>PAD</code> and 1 <code>EPAD</code> are inserted, and the next group, 「晴れです」 ("will be sunny"), starts 5 frames later (frame 25). People speak at about 7 morae per second, which is about 4 tokens per second. There are 12.5 frames per second, so even while speaking, more than half the frames are "pauses". The <code>pause</code> tokens adjust which frame each word is placed in. In the Japanese version, each bunsetsu (「明日は」 ("tomorrow"), 「晴れです」 ("will be sunny")) is placed as one group in consecutive frames, with a <code>pause</code> between groups.

## A.5 Text comes out 3 frames ahead of sound

A token output by the thinker does not become sound at once. The talker outputs the sound of a word 3 frames (240 milliseconds) after receiving the token. This lets the talker see the next few tokens before deciding how to pronounce it.

So the time until the first sound of the reply is roughly given by this formula.

> Latency until it is heard ≒ (number of frames waited after the end of the user's speech before outputting <code>SE</code> + 6) × 80 milliseconds

The "6" is made up of the 2 frames of <code>SE</code> and <code>EPAD</code>, the 3 frames by which text runs ahead, and 1 frame because the talker's output lags by 1 frame. So even if it starts speaking without hesitation, the structure takes 0.48 seconds. The measured median of 0.72 seconds (synthetic speech of the sealed set) corresponds to waiting 3 frames after the end of the user's speech before outputting <code>SE</code>. In the example in A.4 too, it waited the 3 frames 13–15, so (3 + 6) × 80 = 720 milliseconds. In the real demo, network and playback delays are added to this.

## A.6 The thinker: what was trained and what was frozen

The body of the thinker is the text-generating part of Qwen3-Omni-30B-A3B-Instruct (48 layers). It is not trained at all. Only the following parts are trained.

| Part | Role |
| --- | --- |
| Ear | Turns the user's sound into vectors the LLM can read |
| Merge layer | Combines "the user's sound" and "the token it output just before" into 1 input |
| Rows for the 17 tokens | The input-side and output-side representations of the new timing tokens |
| LoRA | Small matrices added to the attention mechanism (the part that decides where in the context to look) of each layer of the LLM |

<b>LoRA</b> is a method that changes the behaviour of a large model by adding small matrices alongside its weights instead of rewriting them directly. Removing them gives back the original LLM. This is why the head can "use the same LLM without the trained parts".

In the paper, the trained parameters totalled about 97.4 million. In saplex-ja, the trained part of the ear is about 37.76 million, LoRA about 13.37 million and the merge layer about 8.39 million, about 60 million in total (a computed value, adding up the counts for each part).

## A.7 The ear: distilling the LLM's own ear for real time

Qwen3-Omni already has an encoder for listening to speech (its original ear). Its output is 1 vector per 80 milliseconds (12.5 Hz), but it is built to process sound in windows (blocks) of 1–8 seconds at a time, so it is not suited to producing 1 vector every 80 milliseconds without delay.

The paper trained a converter that reads the codes of the audio codec Mimi as a new ear. saplex-ja did the same at first, but it was weak at understanding real Japanese speech, which led to the "turning point" in 2.3.

What we finally adopted is <b>the original ear, rebuilt so that it can listen 80 milliseconds at a time</b> (the student). The student is trained to reproduce, while listening 80 milliseconds at a time, the vectors that the teacher (the original ear) produces when it hears the speech all at once. This is the <b>distillation</b> mentioned in 2.3. For training we used 400 hours of J-CHAT.

This approach follows a study called <b>D2</b> (Dialogue-to-Duplex; MIT and the MIT-IBM Watson AI Lab, October 2026). D2 is a method for rebuilding a turn-based spoken dialogue model into a full-duplex one, and it has also been tested on Qwen3-Omni. Its stage 1 is the procedure of distilling, with the original audio encoder as the teacher, a student that can listen a little at a time. From this stage we borrowed the following points.

- The student is not a separate model built from scratch, but the original encoder itself, rebuilt (it has the same structure as the teacher and starts training from the teacher's weights).
- Within an 80-millisecond chunk, the student may look at the sound before and after; across chunks, it looks only at past sound.
- The training objective is to make the difference between the teacher's and the student's outputs (L1 distance) small and to align their directions (cosine similarity). Which parts are trained, their learning rates and the number of updates (30,000) are also D2's settings.

For distillation, D2 used about 338 hours of English read speech (LibriSpeech) and about 66 hours of data that includes sounds other than voice (AVQA). We replaced these with about the same amount of Japanese dialogue speech (400 hours of J-CHAT). On the other hand, we did not use D2's stage 2 (the procedure that rearranges turn-based dialogue data onto 1 timeline and trains full-duplex conversation). From that stage we borrowed only the choice of which parts of the ear to keep training (we used it in the listening and answer-distillation stages). Conversation training follows the original paper's recipe as it is (frozen LLM, 17 timing tokens, a separately prepared talker).

We checked the effect of the replacement with only the ear replaced (the LLM still frozen, no LoRA). The character error rate on real speech (Common Voice) fell from 58.0% with the best setting of the Mimi ear to 19.8%, and the processing of 1 step also fit within 80 milliseconds (within 53 milliseconds, excluding the slowest 1%). However, it still does not match the original ear, which hears the speech all at once. When the same LLM, used turn-based, was given the 51 fact questions on real speech, it answered 39 with the original ear and 28 with the student ear. This is why the smart-mode head listens with the original ear, not the student (A.10).

After it is finished in the first half of training, this ear is frozen. In the second half of training (conversation, interruptions, backchannels), only the LoRA, the token rows and the merge layer change.

## A.8 The order of training (curriculum)

```mermaid
flowchart TB
    S0["Ear distillation<br/>imitate the teacher's ear"] --> S1a["1a Listening<br/>turn heard sound into text"]
    S1a --> S1b["1b Answer distillation<br/>listen and answer"]
    S1b --> S2["2 Timing of pauses<br/>place words in the right frames"]
    S2 --> S3a["3a 2 channels<br/>separate the listening side and the speaking side"]
    S3a --> S3b["3b Multi-turn conversation"]
    S3b --> S4a["4a Interruptions"]
    S4a --> S4b["4b Backchannels"]
    S4b --> SH["LoRA for the head<br/>delegation and reading the script aloud"]
```

- <b>1a (listening)</b>: connects the ear to the LLM with the task of listening to sound and transcribing it.
- <b>1b (answer distillation)</b>: the teacher reads a question <b>as text</b>, and the student hears the same question <b>as sound</b>. The student's way of answering is brought close to the teacher's. This stage teaches it to "answer the same way when hearing it as sound as when reading it as text".
- <b>2 (timing of pauses)</b>: in a form where only 1 person speaks, it learns which frame to place each word in.
- <b>3a, 3b (conversation)</b>: the user's sound and the agent's speech are handled as 2 streams flowing at the same time.
- <b>4a, 4b (interruptions, backchannels)</b>: it learns situations where voices overlap.
- <b>A safeguard from 3a on</b>: a term that keeps the output from drifting far from the model of the previous stage is added to the training objective (loss). This prevents the original LLM's choice of words from breaking down while it learns timing.

The final model's training was 3,188 updates for 3b, 1,263 for 4a and 1,000 for 4b. The 3 stages together took just under 7 hours on an H200, about 42 dollars (the 52 dollars in the table in 6.2 includes the earlier "timing of pauses" and "2 channels" stages).

## A.9 The talker: turning tokens into voice

The talker is a model with the same structure as Moshi. Its starting point is LLM-jp-Moshi-v1; we froze its 32 layers and trained only LoRA and a conversion layer that passes the thinker's tokens to the talker.

- <b>Input</b>: only the tokens output by the thinker. The user's sound does not go in.
- <b>Output</b>: 8 voice codes per frame. The Mimi decoder turns them back into a waveform.
- <b>Speed</b>: 14.6 milliseconds per step (median).

The frame is 80 milliseconds to match the audio codec Mimi (12.5 frames per second).

<b>The starting point need not be LLM-jp-Moshi-v1.</b> LLM-jp-Moshi-v1 is the only one we tried, but a model that meets the following conditions should work as a talker with the same procedure.

- <b>It takes text 1 frame at a time and gives out voice 1 frame at a time.</b> The thinker emits 1 token per frame, and the voice comes out 3 frames later. The model must be able to keep this correspondence in time. A model of the same type as Moshi lines up a sequence of text and a sequence of voice codes on the same frames as it generates them, so it fits as it is. Technically, though, it need not be of the Moshi type. Speech synthesis that takes text a little at a time and gives out voice a little at a time (streaming TTS) should also be usable, if it stays silent in the frames where it should and can stop at once when interrupted. Speech synthesis that receives a whole sentence before reading it aloud does not fit.
- <b>It already speaks the target language.</b> All we added were LoRA and the conversion layer for the input. Pronunciation and readings rely on what the starting model already has.
- <b>Its way of splitting text may differ.</b> The thinker's tokens are passed through Qwen3-Omni's embedding table (frozen) and the trained conversion layer. The starting model may use a different tokenizer. LLM-jp-Moshi-v1 also uses a different tokenizer from Qwen3-Omni.
- <b>Its license allows using the modified weights, commercially too.</b> LLM-jp-Moshi-v1 is Apache-2.0. J-Moshi has a non-commercial license, so we did not use it as the starting point (B.7).
- <b>It fits within 80 milliseconds on the same GPU as the thinker.</b> 1 step of the talker took 14.6 milliseconds (median).

For English, the English model the paper used is a candidate (if it meets the license condition). As a completely different route, there is also the option of fine-tuning the talker that comes with the LLM. D2 takes this route, and it is also the one we want to try next (chapter 8, A.13).

## A.10 The head: making the same LLM write the answer, used a different way

This is the inner mechanism of smart mode, described in 4.2.

The design of putting a slow but smart model behind a fast-speaking model was inspired by a study called <b>KAME</b> (Sakana AI, 2025; presented at ICASSP 2026). KAME runs a real-time spoken dialogue model based on Moshi (the front end) side by side with a text LLM (the back end). While the user is speaking, speech recognition keeps sending the partial transcript to the back end, and the front end speaks while receiving the candidate answers returned by the back end as hints. In the evaluation in the KAME paper (part of a question set called MT-Bench turned into speech; GPT-4.1 as the back end), the average score for answer quality rose from 2.05 with Moshi alone to 6.43, and the median latency to reply did not change (the cascade method scores 7.70, but its median latency is 2.1 seconds).

The saplex-ja head borrows this idea of a "front end and back end". It is also the same in that the front end is trained to be able to use the back end's answers (KAME trains the front end on synthetic dialogues with hints that imitate the back end's answers; we trained the mouth's LoRA on data that includes examples with scripts: the 25,503 examples in 4.2, of which those with scripts are the 10,374 with delegation). We changed how it is added in the following 3 points.

|  | KAME | saplex-ja |
| --- | --- | --- |
| Back-end model | A separate text LLM. The user's voice is turned into text by speech recognition before being passed on | The same LLM as the mouth, with the LoRA removed. It hears the voice directly with the original ear |
| How the answer is passed | A 4th input stream is added to the front end, and the answer is fed into it | No new stream is added; it is read into the mouth's context as text |
| When it is passed | From the middle of the user's speech, the candidates are updated and passed many times | Passed only when the user has finished speaking and the mouth has delegated. No updates along the way |

We used the same LLM for the back end because, as seen in 2.3, this LLM can answer when used turn-based. Neither the weights nor speech recognition are added. As for how to pass the answer, the plan said to first try passing it as text, and to try a 4th stream like KAME's only if numbers and names were often copied wrongly or the processing of 1 frame could not keep up. Passing it as text kept up with the processing, but copying errors were 6 of 30 cases (exactly 20%), which did not meet the target of under 20% (4.3). We have not yet tried the 4th stream. It is the next candidate for reducing copying errors.

- <b>No weights are added.</b> The head is the same LLM as the thinker with the LoRA removed. On the same GPU, the same weights are used in 2 ways: "with LoRA (mouth)" and "without LoRA (head)".
- <b>The ear is the original ear.</b> The head listens to the speech with the LLM's original ear, in windows of 8 seconds each. While the user is speaking, it listens to each window as soon as it is filled.
- <b>It is built not to get in the mouth's way.</b> The head's computation is cut into small units, and only the units expected to fit in the time left between the end of the mouth's step and the next frame are run (if one is slower than expected, the next step is delayed by that much).
- <b>It starts writing the script when 3 quiet frames have passed in a row</b> (1 if the mouth has already delegated). If the user then starts speaking again, the script is thrown away.
- <b>The script is passed to the mouth between frames.</b> Only when the mouth has delegated and the user's utterance has ended are the script's tokens read into the mouth's context, in the order they are written. The mouth speaks in its own words while looking at them. The script started reaching the mouth a median of 0.56 seconds after the user finished speaking.
- <b>It does not wait too long.</b> If no script has come after 8 seconds, the mouth gives up on delegation and goes on speaking by itself.

We made the mouth "read the script and speak" rather than "turn it into sound as it is" because, in our view, it is the mouth that decides the timing of speech (which word to place in which frame). The price is that it sometimes copies numbers and names wrongly (see 4.3).

## A.11 Interruptions stop it through training, not rules

When the user starts speaking while the agent is talking, the thinker, in the speaking state, chooses <code>SS</code> (finish speaking). This too is behaviour learned in training; there is no rule such as "stop if the user's voice is louder than this".

For the release model, we chose not to fix behaviour with rules at the output stage. In our view, a rule would also stop for coughs, backchannels and room noise. We wanted the model to judge "is this an interruption or a backchannel?" from the context, so we left it to the model. As written in chapter 5, that judgement is not yet good enough.

## A.12 Computing resources needed

- The GPU is 1 H200 (nominal memory 141 GB). Usage was about 82 GB in fast mode and about 84 GB in smart mode, with a peak of about 111 GB (values shown by the monitoring tool; the same display shows the whole GPU as about 150 GB).
- 1 GPU can serve only 1 person talking at a time.
- It does not fit on a GPU with 80 GB of memory. We did not try making the model lighter by coarsening its numbers (quantisation) this time.

## A.13 Looking back: what if conversation training had also followed D2?

saplex-ja borrows from D2 only the way the ear is built; conversation training follows the original paper's recipe as it is (A.7). After finishing, we put our numbers next to those in the D2 paper. There were both points where following D2 for conversation training too (its stage 2) might have been better, and points where the current combination looks better.

D2's stage 2 rearranges about 580 hours of turn-based dialogue data and about 100 hours of audio question answering data onto 1 timeline and trains full-duplex conversation. For the voice, it fine-tunes the talker that comes with the LLM. In training, it adds LoRA to both the thinker and the talker. The number that sets the size of a LoRA (its rank) is 128, which is 8 times the 16 of saplex-ja's thinker.

<b>The original paper's recipe or D2's: which is better at what?</b> We put side by side the numbers that each paper reports for itself (for the original paper, the tables its authors publish). Both use the English Full-Duplex-Bench v1.0, but the way of measuring seems to differ a little: the numbers for the same Moshi differ between the 2 papers. So we added the Moshi number from each paper's own table as a yardstick. Only in the row on interruptions do the Moshi numbers of the 2 papers differ widely (0.77 and 3.40), so there we added PersonaPlex. In that row the LLM used for scoring also differs (GPT-4-turbo and GPT-4o). The rightmost column is what we learned in Japanese with saplex-ja. In Japanese we tried only the original paper's recipe; of D2's recipe we tried only the ear (stage 1).

| Aspect | The original paper's recipe | D2's recipe (80-millisecond chunks) | Which is better | In Japanese (saplex-ja) |
| --- | --- | --- | --- | --- |
| Share of hesitations it waited through | 83.0% (Moshi: 1.5%) | 21.3% (Moshi: 0.0%) | <b>The original paper</b> | 60–75% on fdb-ja (it started speaking in 25–40%; 5.6) |
| Backchannels | Backchannels are a stage of training, and the frequency of giving backchannels is reported (0.073 per second; Moshi: 0.001) | The paper neither describes nor evaluates backchannels | <b>The original paper</b> (D2 did not measure it) | It learned backchannels, but it stops at the user's backchannels (it kept speaking in 41–44%; 5.5) |
| Time until it starts speaking | 0.44 seconds (Moshi: 0.27 seconds) | 0.52 seconds (Moshi: 0.62 seconds) | <b>D2</b> (an estimate, relative to Moshi) | 0.77–0.79 seconds on fdb-ja. It always started speaking when its turn came (3.2) |
| Quality of the reply after an interruption (out of 5) | 2.68 (PersonaPlex: 4.21) | 4.56 (PersonaPlex: 4.43) | <b>D2</b> (an estimate, relative to PersonaPlex) | We did not measure the quality of the reply. The share of interruptions where it stopped was 86–88% on fdb-ja (5.4) |
| Intelligence left after going full duplex | No number on the same yardstick (the evaluations the paper names are Full-Duplex-Bench and InteractionBench) | Overall score of 70.1 on VoiceBench (an English benchmark of how well a voice assistant answers). Qwen3-Omni, used turn-based, scores 86.8 | <b>D2</b> (an estimate, taken together with the column on the right) | With the original paper's recipe, much of the intelligence was lost. On the 45 questions of the fact test with real speech, fast mode answers 12 and smart mode 24, against 35 turn-based |
| Voice | A separately prepared Moshi-type talker, trained on synthetic speech | The talker that comes with the LLM, fine-tuned on a single synthetic voice | Unknown | A robotic voice that misreads kanji (5.1, 5.2). We have not yet checked the Japanese voice of D2's recipe |
| Amount of training | About 30 GPU-hours for the thinker and 2.65 hours for the talker (1 B200) | About 14 hours of elapsed time on 4 GPUs (stage 1: 1.7 hours; stage 2: 12.5 hours; about 57 GPU-hours) | About the same (the GPUs differ, so it is hard to compare) | Training itself cost about 90 dollars (6.2) |
| LoRA added to the LLM | The thinker only; rank 16 | The thinker and the talker at rank 128; the audio encoder at rank 32 | <b>The original paper</b> (smaller) | The thinker at rank 16 (as in the original paper); the ear at rank 32, as in D2 |
| What is public | The inference code and English weights (the license of the weights is undecided) | The paper gives only a link to a demo page | <b>The original paper</b> | saplex-ja publishes its code and weights |

In short, the original paper's recipe seems better at handling hesitations and in how small its LoRA is, and D2's recipe seems better at intelligence and at replying to interruptions. Only the original paper deals with backchannels (the speed of starting to speak and the quality of the reply after an interruption are estimates). This is why we want to take D2 as the base and bring in the original paper's handling of timing (chapter 8).

<b>Where D2's recipe looks better.</b>

- <b>More intelligence is left.</b> D2 keeps about 80% of the turn-based overall score. saplex-ja's fast mode answers only 12 of 45 questions where the same LLM used turn-based answers 35, and we added the head to make up for that. If the speaking side itself were smart, the head might not be needed. In that case, copying errors from the script, and reading the script on after being interrupted (5.4, 5.7), would not happen either.
- <b>The voice and the readings might change.</b> saplex-ja's biggest weaknesses (misreading kanji, a robotic voice) come, we think, from the separately prepared talker and its training data (an estimate; 5.1, 5.2). However, D2 also trains its talker on a single synthetic voice, so the same problems may remain. Also, we have not yet checked how good the Japanese of Qwen3-Omni's own talker is.

<b>Where the current combination looks better.</b>

- <b>Handling hesitations.</b> D2 scores 21.3% with 80-millisecond chunks, and the paper lists this as a limitation (61.6% when the chunk is lengthened to 1,040 milliseconds). saplex-ja does not meet its target either (5.6), but it seems to do better here. We have not checked why.
- <b>Backchannels.</b> The original paper has backchannels as a stage of training. The D2 paper does not deal with backchannels. To add backchannels, we think the original paper's way is the place to start.
- <b>Less is added to the LLM.</b> The LoRA added to the thinker has one eighth of D2's rank. The talker is a separate part, so the voice alone can be remade.

<b>A caveat on the comparison.</b> D2's numbers are from English benchmarks (VoiceBench, Full-Duplex-Bench). saplex-ja's numbers are from our own Japanese evaluation and fdb-ja. The language, the questions and the scoring all differ, so putting them in 1 table does not tell us the size of the differences. It is a guide to the direction only.

<b>If we try it next.</b> We plan to take D2's stage 2 training as the base and extend it by bringing in the original paper's timing tokens, our bunsetsu-level data, and data for hesitations, interruptions and backchannels (chapter 8). Before that, 2 things can be checked cheaply: listening to the Japanese of Qwen3-Omni's own talker, and a small trial with a larger LoRA (about 25–35 dollars per run, an estimate) to see whether fast mode gets more facts right and whether turn-taking holds up.

---

# Deep dive B: Data (how we made the conversation data)

## B.1 Why we synthesised it, and what constraints we set

Full-duplex training needs "conversations in which the 2 people's voices are on separate channels and it is known when each word was spoken". We found no large dataset in Japanese that meets these conditions and is free to use. So we decided to synthesise conversations from scratch. The paper also used synthesised dialogue speech to train the talker, and had the frozen LLM itself write the thinker's replies (the paper does not say whether the user speech for the thinker was synthesised or recorded, and the data is not public either).

The constraints we set ourselves when making the data were as follows.

- <b>Use only models and data whose terms of use we could confirm.</b> We do not use anything with unclear terms, even if it looks like it performs well.
- <b>Do not train the talker on real people's voices.</b> The agent's voice is only a synthetic voice made from a description.
- <b>Keep real speech only in private storage.</b> We do not redistribute it. We do not try to identify speakers.
- <b>Do not record or store the speech of users who talk to the demo.</b>
- <b>Do not use evaluation voices and speakers for training.</b>
- <b>Keep costs within the monthly cap.</b> At first 840 dollars a month; from December 10, 2,000 dollars a month together with other work.

## B.2 The overall process

```mermaid
flowchart TB
    T1["① Write the user's utterance<br/>Gemma 4"] --> T2["② Write the agent's reply<br/>the frozen thinker itself"]
    T2 --> T3["③ Decide the readings of numbers, counters and names"]
    T3 --> T4["④ Voice it<br/>Qwen3-TTS"]
    T4 --> T5["⑤ Measure when each word was spoken<br/>Qwen3-ForcedAligner"]
    T5 --> T6["⑥ Quality check<br/>recognise it again and see whether the kana match"]
    T6 --> T7["⑦ Lay it out on a timeline<br/>gap before the reply, hesitations, interruptions, backchannels"]
    T7 --> T8["⑧ Turn it into the correct token sequence for each frame"]
```

<b>We had the frozen thinker itself write the agent's replies.</b> This follows the paper's idea and is the most important design choice. What we want to teach in training is "when to speak", not "what to say". If another model wrote the replies, the LoRA would also learn "the other model's way of speaking". The aim is that, if we use the text written by the thinker itself, saving its token sequence exactly as it is, what the LoRA learns will be mainly timing.

Replies were filtered on these conditions: 1–2 sentences, at most 60 tokens, Japanese characters only. 67% passed, and the most common reason for failing was "wrote 3 or more sentences".

<b>We made the voices with Qwen3-TTS.</b> Using its feature for designing a voice from a description, we made 1 voice for the agent and 200 voices for users. The user voices are split into 157 for training, 10 for dev and 33 for the sealed set. The sealed voices are never used until the final evaluation. For speech synthesis alone, making 1 hour of audio cost about 0.29 dollars (writing the text, measuring the timing and checking cost extra).

<b>We measured timing on an 80-millisecond grid.</b> The share of bunsetsu starts measured by 2 separate methods that agreed within 1 frame is 96.7%.

The <b>quality check</b> puts the generated audio through speech recognition again, converts it to kana and compares it with the script. Audio whose kana character error rate was above 10% on the agent side or 20% on the user side was remade (up to 3 times).

## B.3 Designing the "events" of a conversation

Conversations that only alternate cannot teach full-duplex behaviour. We inserted the following events with set probabilities.

| Event | How we made it |
| --- | --- |
| Gap before the reply | Short after a complete utterance (median 4 frames), long after an unfinished one (median 8 frames). 5% are slow replies of 1.5–3 seconds |
| Hesitation | Synthesise the whole utterance in 1 go and stretch the silence in the middle to 0.6–2.5 seconds. If it is cut in the middle and synthesised separately, the intonation sounds finished even though the sentence is not |
| Interruption | Overlap the user's utterance by 0.3–0.8 seconds in the middle of the agent's reply. At first it was 0.88–1.36 seconds, but the model was slow to stop, so we shortened it |
| Agent backchannel | Inserted at 40–60% of the clause boundaries in the user's long talk of 20–40 seconds |
| User backchannel | A backchannel overlapped in the middle of 30% of the agent's replies of 3 seconds or longer |
| Confusable pairs | Pairs that start the same but mean different things, such as 「うん」 ("uh-huh", a backchannel) and 「うん、待って」 ("uh, wait", an interruption) |

## B.4 Scale

The amount of synthetic data made up to the first model is as follows.

| Data | Hours |
| --- | --- |
| Single questions and answers | 23.8 hours + 27.3 hours |
| Kanji-coverage sentences (15,000 written, about 12,000 passed the check) | 23.5 hours |
| Dialogues (prototype and mass production) | 17.5 hours + 111.2 hours |
| Dialogues with interruptions | 15.5 hours |
| Long talk with backchannels | 40.5 hours |
| <b>Total</b> | <b>About 259 hours</b> |

To train the talker, we used the agent-side audio of the 19,094 training items (239 hours). This talker is also used as it is in the final model. For training the final thinker, in addition to the table above, we newly synthesised about 2,700 synthetic dialogues and the agent audio that replies to real-speech users (for about 6,400 conversations).

The paper's training uses at most tens of thousands of dialogues per run, about 1,150 hours for the largest training run (the dialogues of the interruption and backchannel stages are reworked from the dialogues of the earlier stage, so the hours of the stages cannot be added together). The Japanese version's synthetic data is about 260 hours up to the first model (of which conversations are about 185 hours). Compared by the amount read in 1 training run too, the Japanese version is about 200 hours at the largest, the interruption stage, so it could be built at a smaller scale than the paper. Separately from this, real speech is used for training the ear and so on (B.5).

## B.5 Real speech: used on the user side only

In the first model, all user voices in the conversation data were synthetic speech (real speech was used for listening training). We judged that this was the cause of the problem of being slow to start speaking to voices it had never heard, and that the ear was the cause of the problem of not understanding the content of real speech. In the replan, along with replacing the ear, we put real speech on the user side of the conversation data.

| Data | What we used it for |
| --- | --- |
| J-CHAT (dialogue speech collected from YouTube and podcasts; about 76,000 hours in all, of which J-Moshi and LLM-jp-Moshi-v1 use about 60,000–69,000 hours) | Ear distillation and listening training. The user side of conversation data (2,655 dialogues from which 1 speaker's voice was extracted, 22.7 hours) |
| Common Voice Japanese (read speech) | Single utterances and user utterances in conversation data. Evaluation sets (speakers not used in training) |
| ReazonSpeech (speech from TV programmes) | Listening training. Single utterances |

In the final training, half to a little over 60% of the training examples (63% in the multi-turn conversation stage, about 51% in the interruption and backchannel stages) have real speech on the user side. This is the share counted by number of items; counted by time, it is 26–37%. The user voices came to 5,404 in total.

<b>No real speech at all is used on the agent side.</b> This is because the talker imitates the voice it is trained on, so we decided not to train it on real people's voices (see 5.2).

## B.6 What we tried and did not adopt

| What we tried | Result | Decision |
| --- | --- | --- |
| An ear of the same kind as the paper's (reads Mimi codes; trained by us in Japanese) | Character error rate on real speech 58.0% (the distilled ear: 19.8%) | Not adopted |
| Extra training of the distilled ear on read speech | Character error rate 3.11 points worse | Not adopted |
| Other ways of building the talker (3 options that train some layers in full: the first 8 layers, every 4th layer, the first 16 layers) | Kana character error rate 25.5% for the first-8-layers option; 94% or more for the other 2 options at the point of a short training run (the LoRA option we adopted: 11.2%) | Not adopted |
| Talker look-ahead of 4 and 5 frames | 4 has pros and cons, 5 could not be trained | Kept at 3 |
| Correction that makes the start-of-speech signal easier to choose | The share of starting to speak during hesitations got as bad as 60% | Not adopted |
| Setting the share of synthetic hesitations to 20% | Real-speech hesitations were only 9% of all hesitations (the model would learn mostly synthetic hesitations) | Lowered to 10% and added more real-speech hesitations (in the final data, about half are real speech) |
| Mixing in real recordings of 2-person conversations (about 43 hours) | Equal or worse on every measure | Not used in the release model |
| Corrections toward more or less delegation to the head, a fallback for when the script is late | Correct answers did not increase. The fallback made the worst processing time 149 milliseconds | Not adopted |

It was a surprise that mixing in real conversation recordings made things worse. These recordings have no labels (who said what and when), and we guess that errors in the automatically assigned boundaries had an effect, but we have not checked.

## B.7 Data we did not use, and why

- <b>Large datasets whose terms of use had clauses that bind even the user's organisation</b> (see chapter 7).
- <b>J-Moshi</b>: its license is non-commercial (CC BY-NC), so we did not use it as the starting point of the talker.
- <b>Tools whose terms of use we could not confirm</b>: another timing-measurement tool, a speech recogniser that transcribes in kana, other speech synthesisers. We made it a rule to use only what we could confirm the terms of.

## B.8 What public data would have made it work better

Here are the things that constrained us.

1. <b>Natural 2-channel Japanese conversation speech</b> that is transcribed by humans and has speaker IDs and utterance boundaries. Interruptions, backchannels and hesitations could be learned from the real thing instead of synthesis. Of the existing corpora, some need a paid contract (such as the Corpus of Everyday Japanese Conversation), and some have a large amount of speech but transcripts from automatic recognition and no information on the original programmes (J-CHAT).
2. <b>A speech recogniser that transcribes in kana</b>, or <b>a reading dictionary with clear terms</b>. This would let us check automatically whether readings are right.
3. <b>Natural, expressive Japanese voices that can be used for training and release.</b> The voice problem comes down almost entirely to this.
4. <b>A word frequency table.</b> It would let us design the kanji-coverage sentence data to match actual frequency of use.

---

# Deep dive C: Evaluation (what we measured, and how)

What we describe here is our own evaluation, used for decisions during development and for the release judgement. For how fdb-ja, used for comparison with other models, was built, see 3.2.

## C.1 What we measured

| What is measured | How | Target |
| --- | --- | --- |
| Turn-taking | The share of cases in which the agent started speaking after the user finished, and the latency | 95% or more, median 1.0 second or less |
| Hesitation | A silence of 0.8–2.0 seconds is inserted in the middle of the user's utterance; the share of cases in which the agent started speaking during it (lower is better) | 30% or less |
| Interruption | Another question is overlapped in the middle of the agent's reply; the share that stopped, and the time to stop | 90% or more, median 1.0 second or less |
| User backchannel | A backchannel is overlapped in the middle of a reply; the share that kept talking | 50% or more |
| Agent backchannel | How often, and where, it gives backchannels during the user's long talk | Frequency, and position (90% or more right after a clause boundary) |
| Multi-turn | 5 questions in a row in the same voice; the share answered on each turn | 90% or more on every turn |
| Fact test | Whether it could answer using numbers, times and names the user said (string matching) | Not worse than the first model |

The hesitation measure must always be read together with the turn-taking measure. A model that is always silent would get a perfect score on hesitation alone.

Whether "the agent spoke" is judged by loudness. An utterance that lasts about 1 second or more counts as "took the turn", and anything shorter counts as a backchannel.

## C.2 Evaluation sets and "sealing"

There are 4 evaluation sets, by kind of voice: synthetic voices designed from descriptions (10 voices for dev, 33 for sealed), 1 voice from a different speech synthesiser (Open JTalk; dev and sealed read different sentences), real speech from Common Voice (speakers not used in training), and hesitation items made from J-CHAT.

A <b>sealed set</b> is a set we decided to read only once, at the release judgement. It is opened only after the pass line, the candidate models and the order of comparison have all been decided, and the reading is recorded. If we looked at it many times during development, we would end up tuning to that set without knowing it. At the release judgement, we read each sealed set once for the candidate models. Every reading is recorded.

There are sealed sets for multi-turn, interruption, the fact test and agent backchannels. Turn-taking, hesitation and user backchannels have no sealed set, and were judged on the dev set values.

## C.3 Results of the release judgement

We show passes and targets not met as they are. Rows without a note are fast-mode values.

| Item | Set | Result | Verdict |
| --- | --- | --- | --- |
| Multi-turn | Sealed, synthetic speech | 92.5% on the lowest turn, median latency 0.72 seconds | Pass |
| Multi-turn | Sealed, Open JTalk | 92.5% on the lowest turn | Pass |
| Multi-turn | Sealed, real speech | 86.0% overall, 77.5% on the lowest turn | <b>Not met</b> |
| Turn-taking | Dev | 97.1% | Pass |
| Keeps talking through a user backchannel | Dev | 65% | Pass |
| Fact test | Sealed, synthetic speech | 62.5% (the first model: 12.5%) | Pass |
| Fact test | Sealed, Open JTalk | 60.8% (the first model: 1.7%) | Pass |
| Fact test | Sealed, real speech, 45 questions | 12 (the first model: 2), 24 in smart mode | Pass |
| On-topic replies (35 questions) | Voices not used in training | 32 (3 of them partial; the first model: 8) | Pass |
| 20 conversations run back to back | Test server | All 20 succeeded | Pass |
| Starts speaking during hesitations | Dev | 35% | <b>Not met</b> |
| Stops when interrupted | 2 sealed sets, dev | 81.7% and 80.0%, dev 70.0% | <b>Not met</b> |
| Position of agent backchannels | Sealed, synthetic speech and Open JTalk | 76.5% and 84.4% (target 90%) | <b>Not met</b> |
| Smart mode: 80% or more of the same LLM used turn-based | Sealed, real speech | 69% (24 questions against 35) | <b>Not met</b> |
| Smart mode: under 20% numbers and names copied wrongly | Sealed, real speech | 6 of 30 cases (exactly 20%) | <b>Not met</b> |
| Smart mode: time to stop when interrupted | Sealed, synthetic speech | 0.48 seconds slower | <b>Worse</b> |

"On-topic replies" was judged by mixing the transcripts of the replies of the first model and the final model and reading them without knowing which model each came from. The reader was not a human but the coding agent (an AI) in charge of development.

Of the 28 questions on which multi-turn on real speech fell short, 20 were counted as failures because of the scoring method (items where it replied to a read-aloud sentence with only a backchannel, and items where it started speaking during the silence at the end of the audio and was counted as "too early"). Excluding these, it is 95.6%. However, the number before exclusion is the official result.

Tuning the model after reading a sealed set would make the sealing meaningless. Fixing things would need retraining and a new sealed set. So this time we did not fix them. We judged that the items that passed (multi-turn on unheard synthetic speech, turn-taking, the fact test, on-topic replies and so on) support the release, recorded the targets not met as "known limitations", wrote them in this article as they are, and made the model a release candidate. This judgement was made, and recorded, by the coding agent to which a human had delegated the decision. Whether to actually release it is decided by a human.

## C.4 Problems with this evaluation

We also write down the weak points of the evaluation.

- <b>No human listened.</b> All judgements were made by programs or by AI. The naturalness of the voice, the correctness of readings and how pleasant the replies feel were not measured.
- <b>Most voices are synthetic.</b> The real speech of Common Voice is also read speech, not the voice of natural conversation. Real rooms, microphones and sound leaking back from the speaker are not included either.
- <b>The sets are small.</b> The sealed fact test (real speech) has 45 questions, with only 3 questions about times. The multi-turn pass line is judged on 40 questions per turn, so the margin of error around 90% is about ±9 points.
- <b>It was measured only once.</b> The model's output involves randomness, but a sealed set can be read only once, so we do not know how much the results vary when repeated.
- <b>The speech recognition used for scoring also makes errors.</b> Speech recognition sometimes returned words even for complete silence. In fdb-ja we dealt with this by detecting speech segments before recognising them.
- <b>Quirks of the measures themselves.</b> The hesitation measure favours a silent model. The interruption measure only looks at "whether it stopped", not at "whether it then responded properly".
- <b>We cannot say for sure that timing got better.</b> On the sealed sets, only the fact test was run on the first model. Compared with the first model on the dev sets, none of the differences in turn-taking, hesitation or keeping talking through backchannels was statistically significant. For interruptions, of the 3 dev sets (items built like the training data, designed synthetic voices, the Open JTalk voice), the share that stopped rose by 23 points with the Open JTalk voice, and the time to stop became about 0.56 seconds shorter with the designed synthetic voices. On the other hand, the latency to start speaking became about 0.16 seconds longer, and the share of taking the turn in the middle when the user keeps talking for 20–40 seconds rose on all 3 dev sets (designed synthetic voices 35% → 75%, the Open JTalk voice 15% → 75%, items built like the training data 68% → 88%). Where we can say the final model clearly got better is whether it hears the content (the fact test and on-topic replies).
- <b>On-topic replies were judged by the side that built the model</b> (C.3).
- <b>The sentences of the real-speech sealed set overlap with the training data.</b> The speakers were not used in training, but in Common Voice many people read the same sentences. In the multi-turn sealed set, 181 of 200 sentences were also read by speakers used in training. What is new is the "voice".
- <b>fdb-ja and our own evaluation disagree on some points.</b> The effect of smart mode on hesitations was 15 points worse on fdb-ja, and no difference in our own evaluation. The share of keeping talking through backchannels is also lower on fdb-ja (41–44%) than in our own evaluation (65%). We do not know why.

---

# Deep dive D: Operations (running the public demo within budget)

## D.1 The overall flow

<b>Turnstile</b>, which appears in the diagram, is a "human or not" check provided by Cloudflare (D.4). The <b>budget ledger</b> is a database that records spent costs and reserved costs (D.3).

```mermaid
sequenceDiagram
    participant B as Browser
    participant P as Static page (Cloudflare Pages)
    participant G as Gateway (small CPU server)
    participant L as Budget ledger (database)
    participant W as GPU worker (H200)
    B->>P: opens the page (the GPU does not run)
    B->>B: Turnstile checks that this is a human
    B->>G: requests a conversation
    G->>G: verifies the Turnstile result
    G->>L: secures a slot and reserves the worst-case cost
    L-->>G: OK if within budget
    G->>W: wakes the GPU only now
    B->>G: asks every 2 seconds whether it is ready
    G-->>B: ready, and a ticket that can be used only once
    B->>G: opens the audio connection with the ticket
    B->>G: microphone audio (every 80 ms, up to 60 seconds)
    G->>W: relays the audio
    W-->>G: agent audio and subtitles
    G-->>B: relays the audio and subtitles
    G->>L: settles on the time actually used
    Note over W: stops 180 seconds after the last use
```

The key point is that <b>the GPU does not start until the budget check is done</b>. Audio passes through the gateway server in both directions. The GPU worker cannot be called directly from outside.

## D.2 The GPU costs nothing while it is not in use

- The <b>page</b> is a set of static files; showing it, playing sample conversations and checking the microphone need no GPU.
- The <b>gateway server</b> is a small CPU-only server that stops if no one comes.
- The <b>GPU worker</b> starts only when a conversation request is accepted, and stops 180 seconds after the last use. Without a signal that the gateway has accepted a request, nothing starts.

Keeping the GPU awake all the time would remove the wait. But keeping it awake for just 1 hour every day would cost about 340 dollars a month, more than the monthly budget (100 dollars). On an individual's budget, there was no choice other than "start only when used".

## D.3 Budget ledger: reserve first, settle afterwards

The budget ledger is the mechanism that makes sure the caps are kept.

1. When a conversation request arrives, the <b>worst-case cost</b> is reserved first. This is 660 seconds, about 2.06 dollars: the start-up wait (300 seconds), the grace period until connection (100 seconds), the conversation (60 seconds), and the time until the GPU stops after the end (180 seconds, plus 20 seconds of cleanup).
2. If adding the reservation would go over the daily or monthly cap, the request is refused at that point. The GPU does not start.
3. When the conversation ends, it is settled on the time actually used, and the difference is returned.
4. A conversation where something broke along the way and it is unclear how it ended is treated as having used the full reserved amount.

For GPU use, "we added it up afterwards and found we had gone over the cap" cannot happen, by design. When something breaks, it fails on the safe side (the side that assumes too much was used). The cost of the gateway's CPU server is outside the ledger (up to about 70 dollars a month if it is accessed non-stop). That cost is held down by a monthly cap set on the cloud side for the whole demo workspace.

The reasons for refusing are, in order: a request from a site that is not allowed, the gateway is closed, the human check failed, an inconsistency in the ledger, the budget cap, the per-person limit on the number of conversations, and full capacity. In every case, the GPU does not start.

## D.4 Turnstile and the per-person limit

Turnstile prevents automated programs from making large numbers of requests and using up the budget. The limit of 2 conversations per person per day is counted with a hash value that identifies the visitor (a value converted into a form that cannot be turned back into the original). The IP address itself is not stored. Neither the audio nor the text of conversations is stored.

## D.5 Cold start: speeding up the GPU's wake-up

The time from waking a stopped GPU until a conversation can begin is called <b>cold start</b>. A model of about 30B has to be loaded onto the GPU and its computation optimised (compiled), so it inevitably takes time.

| State | Time until ready |
| --- | --- |
| The authors' English demo (reference; no head) | 159–210 seconds |
| Before the improvements (including head preparation) | 294–318 seconds (270–281 seconds the 2nd time on the same machine) |
| After the improvements: until fast mode can talk | 89–96 seconds (about 102 seconds at worst from the request) |
| After the improvements: until smart mode can talk | 118–128 seconds (likewise, about 135 seconds) |

4 improvements worked.

1. <b>Cache the compilation results.</b> Optimising the computation took 67–73 seconds; by saving the results and loading them, we cut it to about 16 seconds. Changing even 1 line of code means rebuilding the cache, so we build it in advance for every release. The first half of the head's preparation (loading the persona and so on) also went from 102–111 seconds to about 19 seconds (we think this is mainly an effect of the same cache). Starting without the cache takes about 378 seconds from the request until the head is ready, which goes over the page's waiting limit (378 seconds is a value from a different test environment, measured from the moment of the request; the table above gives the time from when processing starts).
2. <b>Load the model directly onto the GPU.</b> Instead of first reading it into CPU-side memory and then sending it to the GPU, we read it directly onto the GPU with 16 parallel streams. 47–60 seconds became about 29 seconds, and the peak of CPU-side memory also fell from about 130 GB to about 27 GB.
3. <b>Skip the file check at start-up.</b> When the cache can be read, the model files have already been checked in advance, so the check at every start-up (about 8 seconds) is skipped.
4. <b>Finish the head after the model is ready.</b> The second half of the head's preparation (about 30 seconds) proceeds after fast mode is ready to talk. People who choose smart mode during that time are asked to choose between waiting up to 60 seconds for the head and starting right away without the head. A conversation started without the head stays without it until the end.

The page waits up to 180 seconds for fast mode and up to 240 seconds for smart mode. The 180 seconds for fast mode is the measured worst case (about 102 seconds) plus 60 seconds for conditions not yet measured (such as waiting for a GPU to be assigned), rounded up. The 240 seconds for smart mode is 162 seconds (the worst case plus a margin), plus 60 seconds to wait for the head and 15 seconds until the start button is pressed (237 seconds), rounded up.

There is also <b>an improvement we do not use yet</b>: saving the whole state of the GPU's memory and restoring from it next time. In a test environment, start-up went from 122 seconds to 42–49 seconds, and the output matched. But we could not test it in the same configuration as the live demo, so it is not used at the time of release.

## D.6 Quality in operation

- We ran 20 conversations back to back, and all 20 ended normally. Audio arrived about 41 milliseconds (at most 61 milliseconds) behind the frame time, and in this test no step went over 80 milliseconds.
- In a test of 16 conversations of 5 turns each, out of 80 turns there was a reply on 78 turns in smart mode and 76 turns in fast mode. Of the 16 conversations, 3 were done by opening the page with automated browser control, and the rest with a program that sends audio directly. In both modes, exactly 1 of the 5 turns got a reply in only 14 of the 16 conversations (87.5%), short of the target (90% or more on each turn), and we recorded this as a known limitation. This test was run with the setting before the conversation length was cut to 60 seconds (176 seconds per conversation). The page used was also not the current demo screen but a separate test page in the repository. We redid the same test with the release combination; the result was a reply on 78 of 80 turns in smart mode and 77 in fast mode, and again, in each mode, 1 turn got a reply in only 14 of the 16 conversations.

These were measured on a temporary test server by playing synthetic speech. We have not yet measured the quality when real people use it in public, with real microphones and connections.

---

# Closing

The paper's claim that "a frozen LLM, with only small added parts, can hold a full-duplex spoken dialogue" also held in Japanese, with the change of replacing the ear. The shape of a conversation, almost always speaking when its turn comes and stopping in most cases when interrupted, was learned from conversation data in which the agent side is entirely synthetic and half to a little over 60% of the user side (counted by number of items) is real speech. We estimate the cost of redoing only the final steps at about 770 dollars including data making and evaluation, of which the training itself is about 90 dollars (actual development, including trial and error, cost about 1,900 dollars). Among Japanese models with public weights, it was level with Haru-122B (preview) on correct answers to single questions, but falls short of Haru-122B on questions asked in a row.

On the other hand, the voice sounds like reading aloud, it misreads kanji, and it stops at backchannels. With the method of adding small parts to a frozen LLM, "when to say it" could be learned to some extent from little data. For "what to say", we draw out only part of the LLM's intelligence (on questions where the same LLM used turn-based answers 35 of 45, fast mode answers 12 and even smart mode 24). "In what voice to say it" cannot be borrowed with this method, and remained an area that needs good data.

Next, we plan to take as the base D2's recipe, which rebuilds a turn-based LLM into a full-duplex one, and extend it by bringing in this paper's handling of timing (chapter 8).

We release the code (training, data generation, evaluation, demo) and documents describing how the data was made and how it was evaluated on GitHub ([https://github.com/s4piru/saplex-ja](https://github.com/s4piru/saplex-ja)). The model weights are released on Hugging Face ([https://huggingface.co/s4piru/saplex-ja](https://huggingface.co/s4piru/saplex-ja)). The training data itself is not released. We hope this helps those who follow the same path and those who find a better one.

---

# References and links

<b>The paper this article implements</b>

- Chen et al., "An LLM Is All You Need: Data-Efficient Adaptation to Full-Duplex, Word-Level Spoken Dialogue", arXiv:2611.14774 (November 2026). [https://arxiv.org/abs/2611.14774](https://arxiv.org/abs/2611.14774)
- The authors' inference code. [https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni](https://github.com/avera-labs/AwakenFullDuplex-Qwen3Omni)

<b>Studies that inspired the design</b>

- Chang et al., "D2: High-Capability Full-Duplex Spoken Language Models from Half-Duplex Backbones", arXiv:2610.17124 (October 2026). We borrowed how the ear is built (stage 1, distilling the audio encoder). [https://arxiv.org/abs/2610.17124](https://arxiv.org/abs/2610.17124)
- Kuroki et al., "KAME: Tandem Architecture for Enhancing Knowledge in Real-Time Speech-to-Speech Conversational AI", arXiv:2510.02327 (ICASSP 2026). It inspired the idea of adding a head. [https://arxiv.org/abs/2510.02327](https://arxiv.org/abs/2510.02327)

<b>Base models</b>

- Qwen3-Omni Technical Report, arXiv:2509.17765. [https://arxiv.org/abs/2509.17765](https://arxiv.org/abs/2509.17765)
- Défossez et al., "Moshi: a speech-text foundation model for real-time dialogue", arXiv:2410.00037. [https://arxiv.org/abs/2410.00037](https://arxiv.org/abs/2410.00037)
- LLM-jp-Moshi-v1. [https://huggingface.co/llm-jp/llm-jp-moshi-v1](https://huggingface.co/llm-jp/llm-jp-moshi-v1)

<b>Japanese full-duplex models, and models used for comparison</b>

- Ohashi et al., "Towards a Japanese Full-duplex Spoken Dialogue System" (J-Moshi), arXiv:2506.02979. [https://arxiv.org/abs/2506.02979](https://arxiv.org/abs/2506.02979)
- NII news release (LLM-jp-Moshi-v1, February 25, 2026). [https://www.nii.ac.jp/news/upload/nii\_newsrelease\_20260225.pdf](https://www.nii.ac.jp/news/upload/nii_newsrelease_20260225.pdf)
- aunvox-duplex-ja. [https://huggingface.co/genai-craft/aunvox-duplex-ja](https://huggingface.co/genai-craft/aunvox-duplex-ja)
- Haru. [https://github.com/higurashi-ai/Haru](https://github.com/higurashi-ai/Haru), introductory article on Haru-4B: [https://blog.higurashi.ai/melte/haru4b/](https://blog.higurashi.ai/melte/haru4b/)
- GPT-Live-1.1 (OpenAI). Model page: [https://developers.openai.com/api/docs/models/gpt-live-1.1](https://developers.openai.com/api/docs/models/gpt-live-1.1), article on its API release: [https://openai.com/index/introducing-gpt-live-1-in-the-api/](https://openai.com/index/introducing-gpt-live-1-in-the-api/)

<b>The line of full-duplex research</b>

- Nguyen et al., "Generative Spoken Dialogue Language Modeling" (dGSLM), arXiv:2203.16502. Learns dialogue from 2-channel audio alone, without text. [https://arxiv.org/abs/2203.16502](https://arxiv.org/abs/2203.16502)
- Veluri et al., "Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents" (SyncLLM), arXiv:2409.15594. Brings time synchronisation into an LLM. [https://arxiv.org/abs/2409.15594](https://arxiv.org/abs/2409.15594)
- Wang et al., "Freeze-Omni: A Smart and Low Latency Speech-to-speech Dialogue Model with Frozen LLM", arXiv:2411.00774. Adds speech input and output while keeping the LLM frozen. [https://arxiv.org/abs/2411.00774](https://arxiv.org/abs/2411.00774)
- Zhang et al., "OmniFlatten: An End-to-end GPT Model for Seamless Voice Conversation", arXiv:2410.17799. Makes a text LLM full duplex in stages. [https://arxiv.org/abs/2410.17799](https://arxiv.org/abs/2410.17799)
- Yu et al., "SALMONN-omni: A Codec-free LLM for Full-duplex Speech Understanding and Generation", arXiv:2411.18138. A full-duplex model that does not use codec codes. [https://arxiv.org/abs/2411.18138](https://arxiv.org/abs/2411.18138)
- Chen et al., "MinMo: A Multimodal Large Language Model for Seamless Voice Interaction", arXiv:2501.06282. A spoken dialogue model trained on about 1.4 million hours of speech. [https://arxiv.org/abs/2501.06282](https://arxiv.org/abs/2501.06282)

<b>Evaluation</b>

- Lin et al., "Full-Duplex-Bench: A Benchmark to Evaluate Full-duplex Spoken Dialogue Models on Turn-taking Capabilities", arXiv:2503.04721. [https://arxiv.org/abs/2503.04721](https://arxiv.org/abs/2503.04721)
- "Full-Duplex-Bench v1.5: Evaluating Overlap Handling for Full-Duplex Speech Models", arXiv:2507.23159. [https://arxiv.org/abs/2507.23159](https://arxiv.org/abs/2507.23159)
- Stivers et al., "Universals and cultural variation in turn-taking in conversation", PNAS 106(26), pp. 10587–10592, 2009. [https://pmc.ncbi.nlm.nih.gov/articles/PMC2705608/](https://pmc.ncbi.nlm.nih.gov/articles/PMC2705608/)
- Inoue et al., "Multilingual and Continuous Backchannel Prediction: A Cross-lingual Study", arXiv:2512.14085. [https://arxiv.org/abs/2512.14085](https://arxiv.org/abs/2512.14085)

<b>Data</b>

- Nakata et al., "J-CHAT: Japanese Large-scale Spoken Dialogue Corpus for Spoken Dialogue Language Modeling", arXiv:2407.15828. [https://arxiv.org/abs/2407.15828](https://arxiv.org/abs/2407.15828), data: [https://huggingface.co/datasets/sarulab-speech/J-CHAT](https://huggingface.co/datasets/sarulab-speech/J-CHAT)
- Common Voice (Mozilla). Available from the Mozilla Data Collective: [https://mozilladatacollective.com/](https://mozilladatacollective.com/)
- Yin, Mori, Fujimoto, "ReazonSpeech: A Free and Massive Corpus for Japanese ASR" (2023). [https://research.reazon.jp/\_static/reazonspeech\_nlp2023.pdf](https://research.reazon.jp/_static/reazonspeech_nlp2023.pdf), data: [https://huggingface.co/datasets/reazon-research/reazonspeech](https://huggingface.co/datasets/reazon-research/reazonspeech)
