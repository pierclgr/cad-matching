# Report

## Approaches considered

- **Render and compare views.** Render line views of each STEP part and
  match them to the views on the drawing. Not chosen: the views have no fixed
  position on the sheet, the parts are randomly rotated, and rendering many
  directions for 14k parts is expensive.
- **One pretrained image encoder for drawings and renders.** Embed the
  drawing and the renders of each part with the same model (e.g. DINOv3), as
  in Blueprint2CAD. No training, but it still needs renders.
- **Dual encoder with contrastive learning.** One encoder for the drawing
  (PNG), one for the 3D geometry, trained on drawing-part pairs to share one
  embedding space, as in OrthoCAD. Chosen as the main direction.
- **3D encoder on point clouds.** Sample points on the part surface and embed
  them with a pretrained model (OpenShape/PointBERT, Utonia). Small details,
  like holes, can get very few points.
- **3D encoder on the B-Rep.** Embed faces, edges and their connections
  directly from the STEP file (BRepNet, MM-CAD BRepFormer). Chosen: it reads
  the exact geometry, and MM-CAD is pretrained on 173k CAD models.
- **Pretrained encoders with light adaptation.** 3,975 training pairs are
  few, and the test set has new shapes. So: start from pretrained encoders,
  keep them frozen, and train only LoRA adapters and a projection head.

## What I built

- **Drawing encoder:** DINOv3 ViT-B/16 with LoRA (rank 16) on the attention
  layers and a linear head to a 256-d space. The whole sheet goes in: the
  long side is resized to 768 px and the sheet is padded to a white square,
  so thin lines and the aspect ratio are kept.
- **Part encoder:** the B-Rep tower of MM-CAD (BRepFormer), with LoRA and a
  linear head. Input: features of up to 192 faces, and the pairwise face
  topology, precomputed once per part. Only geometry and topology are read
  from the STEP files, never names or metadata.
- **Random rotations:** each part is moved to a canonical pose from its
  principal axes. When two axes or a sign are ambiguous, every plausible pose
  is kept, and a part scores its best pose.
- **Training:** symmetric InfoNCE with a learnable temperature. Drawings of
  copies of the same part are positives, never negatives. The 3,975 drawings
  are split 3,378 / 597 by part group, so validation parts are unseen, like
  the test set. 20 epochs; the best epoch is chosen by validation top-1.
- **Negative parts:** 20% of the unlabelled gallery parts (1,782, never
  test parts) are added to the training batches with no drawing, only as
  wrong parts for the drawings. The held-out parts are hidden among the
  unlabelled parts, so about 20% of them may be among these negatives: the
  model sees their geometry, never with a drawing.
- **`NO_MATCH`:** each validation drawing is scored against the whole
  gallery twice, with its part in the candidates and with all its copies
  hidden, as in a gallery where the part was removed. The cutoff on the best
  score that separates the two cases best is saved in the checkpoint. Below
  it, `NO_MATCH` comes first, followed by the best parts.

## Metrics

The engineer reads the list from the top, so I use:

- **Top-1 accuracy** (a correct `NO_MATCH` counts as right): how often the
  first part they open is the right one.
- **MRR@10:** how far down the list the right part is, so how many wrong
  parts they open first.
- **`NO_MATCH` errors, by type:** a false `NO_MATCH` costs the most, because
  the engineer stops looking for a part that exists and searches by hand. A
  missed `NO_MATCH` only costs the time to check ten wrong parts.

| Set | Top-1 | MRR@10 |
|---|---|---|
| Validation (597 drawings, best epoch) | TODO | TODO |
| Test (1,104 drawings) | TODO | TODO |
| Reference baselines (test) | 10% / 29% | |

The test numbers rank each drawing against every copy and pose of the test
parts, not the whole gallery, and without `NO_MATCH`. TODO: `NO_MATCH`
acceptance and detection rates from the calibration.

## How it went

TODO: learning curves, what changed the results, and what did not work. In
float32, batch 64 does not fit in 80 GB, so `full_b32` trained with batch
32; the later runs use batch 64 in bfloat16.

## Failure modes

TODO: after the test run, group the wrong answers by type of part and
error.

## What I would do next

TODO: after the failure analysis.

## Use of AI tools

I used coding agents for the first brainstorming, for long question and
answer sessions on the design, and then to build the code infrastructure.
