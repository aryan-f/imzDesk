# Optical images and registration

Each MSI can be associated with one optical image: a common image format
(PNG, JPEG, TIFF, …) read with Pillow, or a whole-slide image in a format
OpenSlide supports. The association, and the affine transform that maps the
optical image onto the MSI, are saved in the image's sidecar.

## Associating an image

In **Optical image**, pick one of the suggested files (images in the same
folder, those starting with the MSI's name first) or browse for one, then
click **Associate**. If the file does not state its resolution, enter it in µm
per pixel. Without one, the optical image is shown with square pixels, about
as large as the MSI, and registration fits only the transform's shape.

Large whole-slide images are shown from the pyramid level that gives a few
optical pixels per MSI pixel.

## Viewing

Tick **Show** and choose:

- **Overlay**: the registered optical image over the MSI in the red view, with
  an opacity slider;
- **Side by side**: the MSI on the left, the optical image in its own frame on
  the right.

## Landmark registration

1. Choose the transform: **rigid** (rotation and translation), **similarity**
   (plus uniform scale) or **affine**.
2. Place a point on the MSI (red view), then the matching point on the optical
   image (yellow view, in side-by-side mode). The *n*-th points of the two
   lists form pair *n*; drag them to refine.
3. The transform is refitted after every change. The table lists each pair's
   residual and the RMS error, in µm.
4. **Save** stores the transform and the landmarks
   (`.imzDesk/<stem>.landmarks.yaml`). **Clear** removes all points;
   **Reset** deletes the stored registration and landmarks.

At least two pairs are needed for rigid and similarity transforms, three for
affine. Remove a bad pair by selecting its row and clicking **Remove pair**.

Automatic registration is planned.
