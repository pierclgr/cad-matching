# Report

## Approaches considered
The main approach was **using pre-trained encoders to embed the STEP files and
the drawings**: the gallery search computes the distance between the drawing
embedding and the embeddings of all STEP files. An image encoder (e.g. DINOv3)
could encode the drawing, but we need a way to encode the CAD file.

### STEP files representations

#### Render the views of the STEP file and encode them with the drawing encoder
No training needed, but it requires rendering. The parts are rotated, so they
need a deterministic alignment to have all views in the same pose. Rendering
~14k parts is expensive, and comparing every drawing view with every rendered
view is complex.

#### Sample a point cloud from the STEP files and encode it with a pre-trained encoder (e.g. Utonia)
Point clouds have limited resolution, so we might lose details needed to tell
similar objects apart (e.g. bolts of different lengths, plaques with a different
number of holes). We also need training to align the two encoders' spaces.

#### Embed faces, edges and their connections directly from the STEP file
We could extract B-Rep features and embed them with a dedicated encoder. Like
the previous approach, but raw CAD features lose no information; the downside is
that the literature has few experiments of this kind. We still need training to
align the spaces.

### Learning modes
With two encoders, we train them to build a shared space, where the image and
the STEP file of the same object get the same embedding and different objects
get different ones. Each object becomes a cluster, while drawings or STEP files
with no counterpart are outliers. A cosine similarity or another metric then
ranks predictions for the input drawing.

#### Dual encoders with contrastive learning task
Train the encoders with a projection head on a contrastive loss (e.g. InfoNCE),
so matching inputs are close and different objects far apart.

#### Dual encoders with classification task
Instead of a contrastive loss, label pairs of inputs: true pairs are *MATCH*,
pairs of different objects are *NO_MATCH*. The *MATCH* probability is the score
to rank results.

### Fitting similarity score threshold
To return *NO_MATCH* for drawings with no match in the gallery, we need a score
threshold. The algorithm always returns the 10 most similar parts by descending
score; if all parts score below the threshold, *NO_MATCH* comes first, followed
by the 9 most similar parts.

The threshold can be fit:
- on a **calibration** set;
- as a **learnable** parameter, with an extra loss term.

## What I built
I built a *contrastive learning task using dual encoders*:

### Drawing encoder: DINOv3
**DINOv3** (ViT-B/16) gives deep, rich representations: drawings have thin lines
and numbers, so we need a strong encoder. We don't have millions of samples, so
the encoder is frozen and adapted with **LoRA** (rank 16). The image is fed at
768px so thin lines are not lost, and its aspect ratio is kept by padding with
white pixels, to avoid distortions (e.g. circles becoming ellipses).

### STEP file encoder: B-REP tower of MM-CAD (BRepFormer)
Only the geometry and topology of up to 192 faces per part are read (never names
or metadata) and encoded by a transformer pre-trained on B-REP features of CAD
files. As above, the backbone is frozen with **LoRA** adapters.

### Rotation normalization
While brainstorming, I found that the B-REP tower is very sensitive to
rotations, and most face features are absolute coordinates, so they change with
translations too. So each part is centred on its surface centre and rotated to a
canonical pose with its longest direction on x and its shortest on z (PCA on its
surface); when this rotation is unclear, we keep all likely rotations and use
the one that best matches the drawing.

### Shared embedding space
Each encoder ends with a linear layer mapping its output to a shared vector
space, so the score between a drawing and a part is their cosine similarity. A 
drawing and its part should get similar vectors, different objects different 
ones.

### Training
I used **symmetric InfoNCE with a learnable temperature**; drawings of copies of
the same object are positives, never negatives. We also learn a score limit t:
an extra loss term pushes each drawing's score with its correct part above t and
with the best wrong part below t, so at inference we return *NO_MATCH* when even
the best part scores below t.

The 3,975 training drawings are split by part group into training (3,378) and
validation (597, 15%), so validation parts are never seen in training. In each
batch, every drawing and its part are a correct pair, and the other drawings'
parts are wrong answers (and vice versa), so wrong answers come for free. On top
of this, we sample 20% of the gallery parts in neither the training nor the test
labels, split them between training and validation in proportion to their
drawings, and add them to the batches as extra wrong answers. Held-out drawings
may show some of these parts (about 20% of held-out parts may be sampled): the
model sees their geometry, but never with a drawing.

I trained for 40 epochs with batch 64 in bfloat16.

### Metrics
In validation and test, each drawing is ranked against the whole gallery (~14k
parts). The engineer reads the list from the top, so I used:
- **Top-1 accuracy**: how often the first part they open is right.
- **MRR@10**: how far down the top 10 the right part is, so how many wrong parts
  they open first.

We have no real drawings without a STEP part, so we create them: for 20% of the
drawings (always the same) we hide every copy of their part from the gallery, so
*NO_MATCH* becomes the right answer and we can measure how well t decides when
to return it. Each metric has two versions:
- **without *NO_MATCH*** (`top1`, `mrr10`): no part is hidden and t is not used,
  so it measures only the ranking.
- **with *NO_MATCH*** (`top1_no_match`, `mrr10_no_match`): the list is built as
  at inference, with t. For hidden drawings, only *NO_MATCH* first is right; for
  the others, *NO_MATCH* before their part is wrong.

The best epoch has the highest validation `top1_no_match`, which rewards both
ranking and threshold.

## How it went

Results of the best epoch (34) of the two runs, with and without extra wrong
answers sampled from the gallery:

| Run | Set | Top-1 | MRR@10 | Top-1, *NO_MATCH* | MRR@10, *NO_MATCH* |
|---|---|---|---|---|---|
| With gallery negatives | Validation (597 drawings) | 24.3% | 35.4% | 21.9% | 30.8% |
| With gallery negatives | Test (1,104 drawings) | 25.3% | 33.7% | 21.7% | 28.8% |
| Without gallery negatives | Validation (597 drawings) | 25.6% | 37.0% | 21.9% | 31.4% |
| Without gallery negatives | Test (1,104 drawings) | 26.0% | 34.0% | 22.0% | 28.7% |

![Learning curves of the two runs](docs/learning_curves.png)

What changed the results (validation, best epoch of each run):
- **Longer training**: top-1 with *NO_MATCH* went from 19.4% to 21.9% with
  gallery negatives, and from 17.6% to 21.9% without; top-1 went from 22.8% to
  24.3% and from 21.6% to 25.6%.
- **The learned threshold**: on test, top-1 with *NO_MATCH* is 21.7%, against
  20.0% for the same model never saying *NO_MATCH*, with the same hidden
  drawings: t finds 23 of the 221 missing parts and loses 4 right answers.

What did not work:
- **Gallery negatives**: the two runs are equal (21.9% in validation, 21.7%
  against 22.0% on test), and the run without them has a higher top-1 (25.6%
  against 24.3% in validation).

Each setting was trained once, with the same seed.

## Failure modes
- **Parts with more than 192 faces**: the B-REP encoder reads at most 192 faces,
  the first 192 in STEP file order. Larger parts are seen only in part, and get
  3.1% top-1 (65 drawings).
- **Busy drawings**: drawings with more lines, views and dimensions do worse:
  measuring busyness by the share of dark pixels, the pipeline reaches 28.0%
  top-1 below 2% dark pixels, 4.0% above 4%.
- **Unclear canonical pose**: parts with 5 or more candidate poses get 9.5%
  top-1, against 20.2% with 2-4 poses and 45.5% with one pose.
- **Unseen shapes**: test parts come from a region of shapes training does not
  cover. When wrong, the model often picks another test part (19% of wrong
  answers, against 8% by chance): it finds the right family of shapes, not the
  right part. In most errors (66%), the picked part is not similar to the right
  one at all.
- ***NO_MATCH* does not find missing parts**: it comes first for about 1 drawing
  in 10, whether the part is missing (10.4%) or not (9.0%), so it only marks
  drawings where the model is unsure. t is learned against 64 parts per batch,
  but at inference some of the ~14k parts usually score above it.

## What I would do next
- **Random rotations as augmentation**: rotate each part at random in training,
  so the STEP encoder learns to ignore rotations and the canonical pose step is
  no longer needed.
- **CAD encoder with more faces**: find a STEP encoder that reads more than 192
  faces, so complex parts are seen in full.
- **Productionize the code**: most of the code is vibe-coded, so I would review
  and simplify it, and add tests for critical parts.

## Use of AI tools
I used coding agents for the first brainstorming, asking them to search and
report techniques used for similar problems, explore the field and help me learn
it. Once I had a main idea, I did an extensive Q&A session with the coding agent
to clarify doubts, take shared decisions and ask for opinions. Finally, with the
design complete, I vibe-coded the whole code infrastructure.
