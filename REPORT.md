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
  directly from the STEP file (BRepNet, MM-CAD BRepFormer). MM-CAD also gives
  a pretrained 2D sketch encoder in the same space.
- **Pretrained encoders with light adaptation.** 3,975 training pairs are
  few, and the test set has new shapes. So: start from pretrained encoders,
  keep them frozen, and train only a small projection layer.
