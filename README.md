![Banner](https://uvgami.com/demos/banner.jpg)

Try it in your browser at [uvgami.com](https://uvgami.com)!

![UVgami](https://uvgami.com/demos/demo.gif)

## Quickstart

> [!NOTE]
> Check the [user guide](https://uvgami.com/docs/) for more detailed documentation.

1. Download the latest `UVgami.zip` release [here](https://github.com/danielboxer/UVgami/releases/latest)
2. Drag and drop the zip file into Blender
3. In Blender, press `Download Engine` in the n-panel

There are [three](#engines) supported engines.

### Automatic Updates

Add this repository URL: `https://uvgami.com/index.json` in Blender

![Elephant](https://uvgami.com/demos/elephant.jpg)

![Elephant 2](https://uvgami.com/demos/elephant_seams.jpg)

![Seam Restrictions](https://uvgami.com/demos/elephant_weights.jpg)

![Ostrich](https://uvgami.com/demos/ostrich.jpg)

![Rhino](https://uvgami.com/demos/rhino.jpg)

## Engines

UVgami has three unwrapping engines, see the [docs](https://uvgami.com/docs/blender/#engines) for more info:

- OptCuts (CPU): [OptCuts](https://github.com/liminchen/OptCuts) by Minchen Li et al. ([paper](https://www.cs.ubc.ca/labs/imager/tr/2018/OptCuts/))
- xatlas (CPU): [xatlas](https://github.com/jpcy/xatlas) by Jonathan Young
- PartUV: [PartUV](https://github.com/EricWang12/PartUV) by Zhaoning Wang et al. ([paper](https://arxiv.org/abs/2511.16659)). PartUV AI segmentation can't be used commercially (NVIDIA license)

## License

The UVgami add-on is GPL-3.0. The engine binaries provided as downloads are under the [UVgami Engine License](https://uvgami.com/engine/LICENSE.txt) and are free to use, including commercially, when you unwrap with the add-on.
