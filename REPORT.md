# Report

## Approaches considered
The main approach considered was **using pre-trained encoders to compute deep representations for the STEP files and
the drawings**: the gallery search computes a distance between the drawing embedding and the embeddings of all the STEP
files. An image encoder (e.g. DINOv3) could encode the drawing, but we'd need a way to encode the CAD file.

### STEP files representations

#### Render the views of the STEP file and encode them with the same encoder of the drawing
No training needed, but it requires rendering the views. The parts in the STEP files are rotated, so they need a
deterministic alignment to have all the views in the same pose. Rendering ~14k parts is also expensive, and comparing
every view of the drawing with every rendered view makes the approach complex.

#### Sample a point cloud from the STEP files, then encode it through a pre-trained encoder (e.g. Utonia)
A point cloud is encoded at a limited resolution, so we might lose details crucial to distinguish similar objects (e.g.
two bolts of different lengths, two plaques with a different number of holes). We also need training to align the
representation spaces of the two encoders.

#### Embed faces, edges and their connections directly from the STEP file
We could extract B-Rep features from the STEP files and embed them with a dedicated encoder. This is similar to the
previous approach, but raw CAD features lose no information; the disadvantage is that the literature has few
experiments done this way. We still need training to align the representation spaces.

### Learning modes
With two different encoders, we need to train them to build a shared representation space, where the two
representations (image, STEP file) of the same object get the same embedding and different objects get different
embeddings. Each object becomes a cluster in the latent space, while drawings or STEP files with no matching
counterpart are outliers outside these clusters. A cosine similarity or another similarity metric could then assign
predictions to the input drawing.

#### Dual encoders with contrastive learning task
We could train the separate encoders with a projection head on a contrastive loss (e.g. InfoNCE), so that matching
inputs are close and different objects are very distant in the shared space.

#### Dual encoders with classification task
Instead of a contrastive loss, we could give binary labels to pairs of inputs: true pairs are *MATCH*, "fake" pairs
(inputs of different objects) are *NO_MATCH*. The probability of the match class is then the similarity score to rank
results.

### Fitting similarity score threshold
To return *NO_MATCH* for drawings with no match in the gallery, we need a threshold on the similarity score. The
algorithm always returns the 10 most similar parts in descending order of score; if all the gallery parts score below
the threshold, *NO_MATCH* is put first, followed by the 9 most similar parts.

The threshold can be fit:
- on a **calibration** set;
- as a **learnable** parameter of the network, with an extra term in the loss.

## What I built
I've decided to build a *contrastive learning task using dual encoders*:

### Drawing encoder: DINOv3
Using **DINOv3** (ViT-B/16) guarantees deep and rich representations of the drawing: with thin lines and numbers in
the drawing, we need a strong encoder. We don't have millions of samples, so the encoder is frozen and adapted with
**LoRA** (rank 16). The image is fed at high resolution (768px) so thin lines are not lost, and its aspect ratio is kept
by padding with white pixels, to avoid distortions (e.g. circles becoming ellipses, objects getting shorter).

### STEP file encoder: B-REP tower of MM-CAD (BRepFormer)
Only the geometry and topology of up to 192 faces per part are read from the STEP file (never names or metadata) and
encoded by a transformer-based network, pre-trained on B-REP features of CAD files. For the same reason as above, I
used a frozen backbone with **LoRA** adapters here too.

### Rotation normalization
While brainstorming, I've found out that the B-REP tower is very sensitive to rotations, and most of its face features
are absolute coordinates, so they change with translations too. So each part is moved to have its surface centre at
the origin, and rotated to a canonical pose with its longest direction on the x axis and its shortest on the z axis
(PCA on its surface); when this rotation is not clear, we keep all likely rotations and use the one that matches the
drawing best.

### Shared embedding space
Each encoder ends with a small linear layer that maps its output to the same 256-number vector, scaled to length 1, so
the score between a drawing and a part is their cosine similarity. A drawing and its part should get similar vectors,
drawings and parts of different objects different ones.

### Training
I've used **symmetric InfoNCE with a learnable temperature**; drawings of copies of the same object are positives,
never negatives. We also learn a score limit t: an extra loss term pushes each drawing's score with its correct part
above t and with the best wrong part below t, so at inference we return *NO_MATCH* when even the best part scores below
t.

The 3,975 training drawings are split by part group into training (3,378) and validation (597, 15%), so the validation
parts are never seen in training. In each batch, every drawing and its own part are a correct pair, and the parts of
the other drawings are wrong answers (and vice versa), so wrong answers come for free from the correct pairs. On top of
this, we sample 20% of the gallery parts in neither the training nor the test labels, split them between training and
validation in proportion to their drawings, and add them to the batches as extra wrong answers. Held-out drawings may
show some of these parts (about 20% of the held-out parts may be sampled): the model sees their geometry, but never
with a drawing.

I trained for 40 epochs with batch 64 in bfloat16.

### Metrics
In validation and test, each drawing is ranked against the whole gallery (~14k parts). The engineer reads the list from
the top, so I used:
- **Top-1 accuracy**: how often the first part they open is the right one.
- **MRR@10**: how far down the top 10 the right part is, so how many wrong parts they open first.

Since we have no real drawings without a STEP part, we create them: for 20% of the drawings (always the same ones) we
hide every copy of their part from the gallery, so *NO_MATCH* becomes their right answer and we can measure how well t
decides when to return it. Each metric has two versions:
- **without *NO_MATCH*** (`top1`, `mrr10`): no part is hidden and t is not used, so it measures only the ranking.
- **with *NO_MATCH*** (`top1_no_match`, `mrr10_no_match`): the list is built as at inference, with t. For the hidden
  drawings, only *NO_MATCH* in first position is right; for the others, a *NO_MATCH* before their part is wrong.

The best epoch has the highest validation `top1_no_match`, which rewards both a good ranking and a good threshold.

## How it went

Results of the best epoch (34) of the two runs, with and without the extra wrong answers sampled from the gallery:

| Run | Set | Top-1 | MRR@10 | Top-1, *NO_MATCH* | MRR@10, *NO_MATCH* |
|---|---|---|---|---|---|
| With gallery negatives | Validation (597 drawings) | 24.3% | 35.4% | 21.9% | 30.8% |
| With gallery negatives | Test (1,104 drawings) | 25.3% | 33.7% | 21.7% | 28.8% |
| Without gallery negatives | Validation (597 drawings) | 25.6% | 37.0% | 21.9% | 31.4% |
| Without gallery negatives | Test (1,104 drawings) | 26.0% | 34.0% | 22.0% | 28.7% |

![Learning curves of the two runs](docs/learning_curves.png)

What changed the results (validation, best epoch of each run):
- **Longer training**: top-1 with *NO_MATCH* went from 19.4% to 21.9% with gallery negatives,
  and from 17.6% to 21.9% without; top-1 went from 22.8% to 24.3% and from 21.6% to 25.6%.
- **The learned threshold**: on the test set, top-1 with *NO_MATCH* is 21.7%, against 20.0% for the same model that
  never says *NO_MATCH*, with the same hidden drawings: t finds 23 of the 221 missing parts and loses 4 right answers.

What did not work:
- **Gallery negatives with 40 epochs**: the two runs are equal (21.9% in validation, 21.7% against 22.0% on test), and 
  the run without them has a higher top-1 (25.6% against 24.3% in validation).

Each setting was trained once, with the same seed.

## Failure modes
- **Parts with more than 192 faces**: the B-REP encoder reads at most 192 faces, and I keep the first 192 in the 
  order in which they appear in the STEP file. Parts with more faces are seen only in part, and get 3.1% top-1 (65 
  drawings).
- **Busy drawings**: drawings with more lines, views and dimensions do worse: keeping into considerations the 
  number of dark pixels to evaluate the business of the drawing, the pipeline reaches 28.0% top-1 with less than 2% of 
  dark pixels, 4.0% with more than 4%.
- **Unclear canonical pose**: parts with 5 or more candidate poses get 9.5% top-1, against 20.2% with 2-4 poses and
  45.5% with a single pose.
- **Unseen shapes**: the test parts come from a region of shapes that training does not cover. When the model is
  wrong, it often picks another test part (19% of the wrong answers, against 8% by chance): it finds the right family
  of shapes, but not the right part. In most errors (66%), the part it picks is not similar to the right one at all.
- ***NO_MATCH* does not find missing parts**: it comes first for about 1 drawing in 10, whether the part is missing
  (10.4%) or not (9.0%), so it only marks drawings where the model is unsure. t is learned against 64 parts per batch,
  but at inference some of the ~14k parts usually scores above it.

## What I would do next
- **Random rotations as augmentation**: rotate each part at random during training, so the STEP encoder learns to
  ignore rotations and the canonical pose step is no longer needed.
- **CAD encoder with more faces**: find a STEP encoder that reads more than 192 faces, so complex parts are seen in
  full and not only in part.
- **Productionize the code**: most of the code is vibe-coded, so I would review and simplify it, and add tests for the
  critical parts.

## Use of AI tools
I used coding agents for the first brainstorming, asking them to search and report the techniques used for similar
problems, explore the panorama and help me gain knowledge on the field and techniques. Once I had a main idea, I did an 
extensive QnA session with the coding agent to clarify doubts, take shared decisions and ask for opinions. Finally, with
the design complete, I vibe-coded the whole code infrastructure.
