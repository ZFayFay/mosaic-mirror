# I rebuilt an Art Basel photo booth. Eight of my twelve ideas survived.

*A webcam mirror that rebuilds you out of thousands of small pictures, running in the browser. I wrote down twelve claims about how to make it better before testing any of them. Eight held, the look I loved failed my metric twice, and a real camera found a problem no test did.*

![Van Gogh's 1887 self-portrait rebuilt from a library of 2,048 NASA images](figures/cover.png)

During Art Basel week in Miami I stood in front of UNK x YOU, a photo booth by the Miami Beach generative artist Jeremy Michael Taylor ([UNKANIVALI](https://www.unkanivali.com)). It shows you, live, as thousands of tiny images, small ones around your face and bigger ones toward the edges. I wanted to rebuild it, put it on GitHub for anyone to play with, and find out which obvious "improvements" actually improve it. I wrote twelve claims down with pass/fail rules before running anything. Eight passed. The two failures that matter most were ones I was sure of: the variable tile sizes that made the booth look so good scored worse on my metric, twice, and using every artwork exactly once more than doubled the error.

## How a photomosaic works

Shrink the camera frame to a grid of colors, then replace each cell with the tile whose color is closest. From far away your eye blurs the tiles back into a face; up close you see the pictures.

In the experiments, each picture is cut into a 128 by 72 grid. A tile covers one cell, a 2 by 2 block or a 4 by 4 block, and a quadtree decides where: busy areas like a face get split into small tiles, flat areas stay big. Colors are compared in CIELAB, a color space built so that equal distances look roughly equally different to the eye. One WebGL shader draws every tile from a single atlas image, so the mirror updates live in a normal browser, and nothing leaves your machine.

## The setup

The default tiles are 2,048 public-domain artworks from the Art Institute of Chicago, released under CC0. To score a version of the method, I rebuilt 100 other artworks from the same collection, mostly paintings, never used as tiles, and measured how far the mosaic's colors were from the original. The metric is the average CIEDE2000 color difference with both images blurred to two pixels per cell, which is roughly what you see from across a room. For scale, painting each 2 by 2 block in the target's own average color scores 3.2, my baseline scores 8.6 and random tiles score 29.3. Every result is a paired comparison over the 100 artworks, with a 95% bootstrap interval (I resample the artworks 10,000 times to see how much the average moves).

What's real and what isn't: the tiles and the 100 target artworks are real images. One test, on flicker, uses a simulated video (a still picture plus camera-like noise), because I had no recorded webcam footage. The only real webcam test was me standing in front of my laptop, and it turned out to matter.

I work in marketing measurement, where the habit of writing the pass/fail rule before you see the data is what separates a lift test from a story. I used the same discipline here. The hypotheses were committed to the repo before the code that tests them, in two rounds.

## What happened in round one

Round one had five claims; three passed and two failed. The quick wins held. Searching all 2,048 tiles for every cell is slow, so I built a lookup table: 32,768 color bins, each holding its 8 nearest tiles. It picked the same tile as the exact search 85% of the time, and when it differed the substitute was nearly as close: error +0.1% (interval −0.1% to +0.3%). It took 2.7 ms instead of 216 ms for 9,216 cells in numpy. A repeat penalty, which skips a tile if the same artwork sits within two cells, raised the number of different artworks per mosaic from 274 to 312 for a 2.7% rise in error. (It also removed every side-by-side duplicate, but that part could not fail, since the rule forbids them.) On the simulated video, keeping last frame's tile unless a new one is clearly better cut the share of tiles changing between frames from 44.2% to 0.5%. That is a best case: a still picture with noise, nobody moving.

CIELAB beat RGB, but it cut the error by only 2.9% (interval 2.0% to 3.8%), short of the 3% bar I had set. The real surprise was the quadtree. With the same number of tiles, variable sizes were 4.6% worse than a plain grid of equal tiles. Small tiles on the face mean big tiles elsewhere, and the big ones cost more than the small ones gain. Put together, the round-one pipeline was 7.5% worse than the plain baseline (interval 6.4% to 8.6%), close to the quadtree's cost plus the penalty's. I kept the variable sizes anyway, because they are what makes the booth look like the booth, and I said so in the README. The booth screen goes further than what I tested: it uses tiles up to 16 by 16 cells, sized mostly by distance from the print frame, and that layout was never scored.

## Round two: quarters, words, and every artwork once

The biggest error left was inside the tiles. A tile matched only on its average color can be dark on top and bright below and still land in a cell that is the opposite. So in round two each tile and each cell is described by the colors of its four quarters. That cut the error by 14.6% (interval −15.6% to −13.5%). I flag one bias: at the scoring resolution a small tile is drawn as exactly its four quarter colors, so the metric leans toward this method. At four pixels per cell, where texture shows more, the gain is 11.7%, smaller but still clear. It is now the default.

Even with better matching, variable tile sizes failed again, 5.2% worse than a plain grid of the same size.

I also added a way to choose tiles with words. CLIP, a model that puts pictures and text in the same space, runs in the page with transformers.js. Type "the sea" and the 512 closest tiles become the library. Without hand labels, I counted tiles whose titles contain a matching word: among CLIP's top 50 they were 9.8 times more common than in the whole collection (median over 9 prompts). Titles miss many true matches, and CLIP may have seen these well-known artworks and their titles in training, so this measures lift, not precision. Restricting to 512 word-chosen tiles did not cost accuracy versus 512 random ones (−3.0%).

The last idea was a print where every tile is a different artwork. This is the assignment problem: about 2,000 tiles, 2,048 artworks, lowest total mismatch. The browser solves it exactly, checked against scipy. The optimal answer beat a simple greedy fill by 14.0%, and a best-first greedy, which did even worse, by 25.3% (that second comparison was added after review, not pre-registered). But against a normal mosaic, where good tiles can repeat, using each artwork once more than doubled the error (+126.3%). It stays as an option for prints, not the default.

![Ten of the twelve tests, with 95% intervals](figures/tests.png)

## What the camera showed me

Then I tried it on myself. In the booth's picture of my friend and me, my orange bag and its strap stayed orange and my T-shirt kept its own color. I wore the same bag in front of my version, and my face, shirt and bag all came out one color. None of my tests had caught it, because none of them used a webcam.

I think three things caused it, though I didn't test them one by one. A slow "color shift" effect I had left on by default moves every color away from its true hue, so my skin and the orange bag drifted together toward green; it is now off. Webcam pictures are flat, so I now stretch the contrast before matching. I also push each small picture 65% of the way toward the color it stands for, a visual choice my experiments never scored. And museum art is muted: only 12 of the 2,048 artworks have a strongly colored average (a chroma above 40 in CIELAB), so there was almost nothing orange to build an orange bag from.

So I built a second tile set from the NASA image library: nebulas, planets, the Sun, Earth from orbit. To keep people out, CLIP and a face detector screened 5,200 candidates and dropped 2,137 photos of people, charts, diagrams and logos before the 2,048 were picked. The NASA set has 188 strongly colored images against the museum's 12, and for 37% of all colors it has a close match, against 18%.

![The same portrait from museum art (left) and NASA images (right)](figures/museum_vs_nasa.jpg)

## What I take from it

Average color error said variable tile sizes were worse, and it said so twice with tight intervals. I believe it. I also kept them, because people judge the booth by whether it feels alive and whether they can find their face, and that is a different question. I report both and don't let the look rewrite the number. The most useful test of the whole project was the one I couldn't pre-register: standing in front of my own camera wearing the orange bag.

If you build anything visual, add one test that uses the real input, however crude. You can try this one in your browser with the museum art, the NASA set, or a folder of your own photos.

*Code, data and every number in this post: [github.com/ZFayFay/mosaic-mirror](https://github.com/ZFayFay/mosaic-mirror). The original idea is UNK x YOU by Jeremy Michael Taylor: [unkanivali.com](https://www.unkanivali.com) and [@unkanivali](https://www.instagram.com/unkanivali/) on Instagram. I saw it at his stand during Art Basel Miami 2026; this is an independent rebuild with no code or images from it. Tiles: the [Art Institute of Chicago open access collection](https://www.artic.edu/open-access/open-access-images) (CC0) and the [NASA Image and Video Library](https://images.nasa.gov/). Cover: Vincent van Gogh, Self-Portrait, 1887, Art Institute of Chicago (CC0), rebuilt from NASA images. CLIP by OpenAI, run with [transformers.js](https://github.com/huggingface/transformers.js); face detection with YuNet from the [OpenCV model zoo](https://github.com/opencv/opencv_zoo).*
