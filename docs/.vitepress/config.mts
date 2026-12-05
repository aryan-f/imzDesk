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
      { text: "Tutorials", link: "/tutorials/" },
      { text: "API Reference", link: "/api/" },
    ],
    sidebar: {
      "/tutorials/": [
        {
          text: "Tutorials",
          items: [{ text: "Coming soon", link: "/tutorials/" }],
        },
      ],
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
