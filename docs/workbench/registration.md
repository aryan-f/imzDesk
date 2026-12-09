# Optical images and registration

An MSI can be associated with any number of optical images, for example an
H&E and an IHC stain of neighbouring sections: common image formats (PNG,
JPEG, TIFF, …) read with Pillow, or whole-slide images in a format OpenSlide
supports. Each one keeps its own landmarks and the affine transform that maps
it onto the MSI, all saved in the image's sidecar. One of them is shown at a
time.

## Associating images

The *Images* list on the *Optical image* page shows the associated images; the
one on display is in bold, and those not registered yet are orange. The **+**
button offers the image files in the same folder (those starting with the
MSI's name first) or lets you choose any other file. Click an image in the
list to show it: its registration and landmarks come with it, so you can
switch back and forth without losing either. Right-click an image to show it,
reveal it in the file manager or unlink it; the trash button unlinks the
selected image together with its registration and landmarks.

![The Optical image page listing two registered images, with the plain H&E WSI selected and its resolution displayed](/screenshots/tutorial-landmarks.png)

If a file does not state its resolution, enter its pixel size in µm. Without
one, the optical image is shown with square pixels, about as large as the MSI,
and registration fits only the transform's shape.

The image you showed last is remembered, and the `imzdesk` package lists it
first (`Image.opticals[0]`), so scripts pick up the image you last worked on.

The optical image first appears at an overview resolution: the pyramid level
that gives a few optical pixels per MSI pixel. Zoom into it in the *Split*
layout and the visible part is streamed in at full resolution, from the
pyramid level that matches the zoom, a moment after you stop moving. Tiles are
read in the background and kept in memory for a while, so going back is quick.
This works for whole-slide images and for large ordinary images alike. The
*Overlay* layout shows the overview only.

![Deep zoom showing cellular detail in the H&E next to its corresponding MSI pixels](/screenshots/guide-deepzoom.png)

## Viewing

The layout buttons in the tool bar show:

- **Split**: the MSI on the left and the optical image on the right, both in
  the MSI's frame. With the link button on, they pan and zoom together, so the
  same tissue stays under the cursor in both.
- **Overlay**: the registered optical image over the MSI, with an opacity
  slider in the tool bar.

![Overlay layout with the registered H&E superimposed on the false-RGB MSI at 50% opacity](/screenshots/tutorial-overlay.png)

The status bar shows the optical pixel under the cursor.

## Landmark registration

1. Choose the transform: **rigid** (rotation and translation), **similarity**
   (plus uniform scale) or **affine**.
2. Pick the *Landmarks* tool (**K**); the views switch to *Split*. Click a
   recognisable spot on the MSI, then the same spot on the optical image (or
   the other way round). The hint on the page says which view needs the next
   click; clicking the same view again moves the point instead. Drag points to
   refine them.
   Landmarks are shown only while the *Optical image* page is open (or the
   tool is active), so they stay out of the way while you label.
3. The transform is refitted after every change, and the optical image moves
   with it. The table lists each pair's residual and the RMS error, in µm;
   unusually large residuals are shown in red.
4. Landmarks (`.imzDesk/<stem>.<id>.landmarks.yaml`, where `<id>` is derived
   from the optical file's name) and the transform are saved
   automatically. The reset button deletes the stored registration and
   landmarks.

![The Landmark tool active in the split view, with seven paired points and the residual table](/screenshots/guide-registration.png)

At least two pairs are needed for rigid and similarity transforms, three for
affine. Remove a bad pair by right-clicking its row and choosing **Remove
landmark**, or by selecting it and pressing **Delete** (or the **−** button).
Select several rows to remove them together.

Automatic registration is planned.
