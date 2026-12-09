# Installation

::: tip Temporary installation method
imzDesk has been submitted to the
[3D Slicer Extensions Index](https://github.com/Slicer/ExtensionsIndex).
Until it is available through Slicer's Extensions Manager, you can run the
extension directly from a checkout of its source code. No build or
compilation is required.
:::

## Requirements

- [3D Slicer](https://www.slicer.org/) **5.12 or newer**.
- An internet connection for the first-time installation of Python
  dependencies.
- The **PyTorch** extension if you want to use pretrained spectral foundation
  models. It is not needed for ordinary image exploration, registration,
  annotation or PCA-LDA modeling.

## Get imzDesk

Download the [source code ZIP](https://github.com/aryan-f/imzDesk/archive/refs/heads/main.zip)
from GitHub and extract it to a folder you intend to keep.

Alternatively, if you use Git, clone the repository:

```sh
git clone https://github.com/aryan-f/imzDesk.git
```

Inside the extracted folder or checkout, locate `slicer/ImzDesk`. That is
the folder containing `ImzDesk.py`, `ImzDeskLib/`, `ImzDeskWidgets/`
and `Resources/`.

## Add the module to Slicer

1. Open 3D Slicer.
2. Go to **Edit → Application Settings → Modules**.
3. Under **Additional module paths**, click the **»** button at the right
   to reveal the **Add** button, then select the `slicer/ImzDesk` folder in
   your checkout. You can also drag the folder from your file manager into
   the path list. Select the folder itself, not the repository root or the
   `ImzDesk.py` file.
4. Click **OK** to confirm the settings, then restart Slicer.

![Slicer's Modules settings with the imzDesk module folder added and the restart-required notice](/screenshots/installation-module-paths.png)

The example shows a Linux path; yours will depend on where you extracted
or cloned the source.

The folder must stay in place: Slicer loads imzDesk directly from it each
time the application starts.

::: details Alternative: launch Slicer from a terminal
If the Slicer executable is on your PATH, you can launch it with the module
folder as a command-line argument instead:

```sh
Slicer --additional-module-paths "/path/to/imzDesk/slicer/ImzDesk"
```

Use the actual path to your Slicer executable if it is not on your PATH.
:::

## Open imzDesk

After restarting, select **imzDesk** from the **Spectral Imaging** category
in Slicer's module selector.

On first use, imzDesk checks for the `imzdesk` Python package and
scikit-learn. If they are missing, click **Install and continue** and allow
the packages to download into Slicer's Python environment. You do not need to
install these separately into your system Python.

Once this is complete, the imzDesk workbench opens.

![The imzDesk workbench immediately after installation, ready to open a workspace](/screenshots/installation-open.png)

UMAP is offered as an additional installation the first time you choose it.
If you want to use Ostanes or DreaMS, install the **PyTorch** extension
from Slicer's Extensions Manager and restart Slicer. imzDesk will then offer
to install PyTorch and the other required Python libraries when you first
use a foundation model. See [Foundation models](./modeling#foundation-models)
for details.

## Updating or troubleshooting

To update a Git checkout, close Slicer, run `git pull` in the repository,
and reopen Slicer. If you downloaded the ZIP instead, replace the extracted
source folder with an updated copy (or update the additional module path
if the folder name has changed). The data and annotations in your own
workspaces are stored separately from the extension source code.

If you cannot find imzDesk in the module selector, check that:

- You are using Slicer 5.12 or newer.
- The additional module path ends in `slicer/ImzDesk` and contains
  `ImzDesk.py`.
- You restarted Slicer after adding the path.

When the extension becomes available through the Extensions Manager,
remove the source-checkout path before switching to the indexed extension
so that Slicer does not load two copies of the same module.

Next: [Prepare your first workspace](/tutorials/workspace).
