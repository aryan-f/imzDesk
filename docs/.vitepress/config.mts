import { defineConfig } from "vitepress";

export default defineConfig({
  title: "imzDesk",
  description: "Mass spectrometry images in Python and 3D Slicer",
  base: "/imzDesk/",
  head: [["link", { rel: "icon", href: "/imzDesk/logo.png" }]],
  cleanUrls: true,
  themeConfig: {
    logo: "/logo.png",
    nav: [
      { text: "Installation", link: "/workbench/installation" },
      { text: "Tutorials", link: "/tutorials/" },
      { text: "Workbench", link: "/workbench/" },
      { text: "API Reference", link: "/api/" },
    ],
    sidebar: {
      "/tutorials/": [
        {
          text: "Tutorials",
          items: [{ text: "Overview", link: "/tutorials/" }],
        },
        {
          text: "In the workbench",
          items: [
            { text: "00 — Prepare the workspace", link: "/tutorials/workspace" },
            { text: "01 — Explore an MSI", link: "/tutorials/exploration" },
            { text: "02 — Visualize spectral structure", link: "/tutorials/false-rgb" },
            { text: "03 — Register optical images", link: "/tutorials/registration" },
            { text: "04 — Annotate tissue", link: "/tutorials/annotation" },
            { text: "05 — Compare tissue regions", link: "/tutorials/comparison" },
            { text: "06 — Evaluate a classifier", link: "/tutorials/modeling" },
          ],
        },
        {
          text: "In Python",
          items: [
            { text: "07 — Read MSI data", link: "/tutorials/python" },
            { text: "08 — Build a custom classifier", link: "/tutorials/python-modeling" },
          ],
        },
      ],
      "/workbench/": [
        {
          text: "Workbench",
          items: [
            { text: "Overview", link: "/workbench/" },
            { text: "Installation", link: "/workbench/installation" },
            { text: "Optical images", link: "/workbench/registration" },
            { text: "Annotation", link: "/workbench/annotation" },
            { text: "Modeling", link: "/workbench/modeling" },
          ],
        },
      ],
      "/api/": [
        {
          text: "API Reference",
          items: [
            { text: "Overview", link: "/api/" },
            { text: "Images", link: "/api/image" },
            { text: "Sidecar files", link: "/api/sidecar" },
            { text: "Optical images", link: "/api/optical" },
            { text: "Transforms", link: "/api/spatial" },
            { text: "Low-level imzML reading", link: "/api/imzml" },
          ],
        },
      ],
    },
    outline: { level: [2, 3] },
    search: { provider: "local" },
    editLink: {
      pattern: "https://github.com/aryan-f/imzDesk/edit/main/docs/:path",
    },
    footer: {
      message: "Released under the Apache 2.0 License.",
    },
    socialLinks: [{ icon: "github", link: "https://github.com/aryan-f/imzDesk" }],
  },
});
