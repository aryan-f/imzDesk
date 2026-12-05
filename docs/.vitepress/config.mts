import { defineConfig } from "vitepress";

export default defineConfig({
  title: "imzDesk",
  description: "Mass spectrometry images in Python and 3D Slicer",
  base: "/imzDeskNew/",
  cleanUrls: true,
  themeConfig: {
    nav: [
      { text: "Workbench", link: "/workbench/" },
      { text: "Python API", link: "/api/" },
    ],
    sidebar: {
      "/workbench/": [
        {
          text: "Workbench",
          items: [
            { text: "Overview", link: "/workbench/" },
            { text: "Optical images", link: "/workbench/registration" },
            { text: "Annotation", link: "/workbench/annotation" },
            { text: "Modeling", link: "/workbench/modeling" },
          ],
        },
      ],
      "/api/": [
        {
          text: "Python API",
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
    socialLinks: [{ icon: "github", link: "https://github.com/aryan-f/imzDeskNew" }],
  },
});
