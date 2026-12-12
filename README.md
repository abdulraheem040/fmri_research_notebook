# Structural guidance for fMRI-to-image reconstruction

Depth mask vs. continuous depth vs. hierarchy-restricted depth prediction, compared inside one matched pipeline.

This repo has the code, per-image results and notes for a small project I did on reconstructing the images a person was looking at from their fMRI scans. It uses subject 1 of the Natural Scenes Dataset (NSD), a CLIP-embedding regression, and a Stable Diffusion unCLIP model to generate the pictures.

The question I wanted to answer is narrow. Reconstructions from this kind of pipeline usually get the *what* right (a street scene, a dog, a kitchen) and the *where* wrong (object position, layout, scale). If you also decode a rough structural signal from the brain data and feed it in next to the semantic one, does the layout get better, and what does it cost you semantically? I tried three structural signals and compared them against a semantic-only baseline on the same 309 held-out images.

The write-up is the paper in this repo's Zenodo record (link below). This README is the practical side: what was done, how to get the data, how to run it, and where I think the results shouldn't be trusted too much.

## The short version of the results

On all 309 held-out test images, with everything else held fixed:

| Condition | PixCorr | SSIM | CLIP distance (lower is better) |
|---|---|---|---|
| Semantic-only baseline | 0.048 | 0.165 | 0.392 |
| Depth | 0.032 | 0.208 | 0.416 |
| Silhouette (thresholded depth) | 0.016 | 0.154 | 0.428 |
| ROI-restricted depth | 0.023 | 0.219 | 0.414 |

Depth and the ROI-restricted depth variant both raise SSIM a lot over the baseline, and both make CLIP distance worse. The silhouette variant doesn't help SSIM at all. So there's a trade-off between getting the layout closer and getting the content closer, at least with the way I'm injecting the structural signal (more on that below, because it's a weak spot).

Paired differences against baseline, with bootstrap 95% confidence intervals and paired t-test p-values:

| Variant | Metric | Mean difference | 95% CI | p | After Bonferroni |
|---|---|---|---|---|---|
| Depth | SSIM | +0.0427 | [0.0333, 0.0521] | 8.7e-17 | significant |
| Depth | CLIP dist. | +0.0247 | [0.0146, 0.0347] | 2.4e-6 | significant |
| Depth | PixCorr | -0.0163 | [-0.0354, 0.0029] | 0.097 | not significant |
| Silhouette | SSIM | -0.0112 | [-0.0200, -0.0024] | 0.013 | not significant |
| Silhouette | CLIP dist. | +0.0360 | [0.0259, 0.0460] | 1.6e-11 | significant |
| Silhouette | PixCorr | -0.0320 | [-0.0494, -0.0147] | 3.2e-4 | significant |
| ROI-restricted | SSIM | +0.0539 | [0.0436, 0.0642] | 1.5e-21 | significant |
| ROI-restricted | CLIP dist. | +0.0228 | [0.0122, 0.0333] | 3.9e-5 | significant |
| ROI-restricted | PixCorr | -0.0253 | [-0.0450, -0.0055] | 0.013 | not significant |

Nine comparisons, so the Bonferroni threshold is 0.05 / 9, about 0.0056. Two of the nine results (silhouette SSIM and ROI PixCorr) stop being significant once you correct for that, and I treat them as directional only.

Please don't compare these absolute numbers to Brain-Diffuser or MindEye papers. My baseline is much weaker than theirs, for reasons listed in the limitations section.

## What the pipeline does

Everything runs for one subject (NSD subject 1) and the first five scan sessions.

1. **Brain data.** I use the prepared single-trial betas (`betas_fithrf_GLMdenoise_RR`) on the `fsaverage` surface, both hemispheres, sessions 1 to 5. That's 5 x 750 = 3,750 trials covering 2,492 unique images. The `nsdgeneral` mask cuts the 327,684 surface vertices down to 37,984 visually responsive ones.

2. **Train/test split by image.** Within those sessions, every image that was shown three times goes to the test set (309 images, 927 trials). Everything else is training (2,183 images, 2,823 trials). The split is by image, not by trial, so no test image appears in training even as a repeat. At test time I average the predicted embeddings across the three repeats of each image.

3. **Semantic regression.** Ridge regression (alpha = 10,000) maps the 37,984 voxel features to the 768-dimensional CLIP image embedding. The targets come from the image encoder that ships inside the unCLIP pipeline, so they live in exactly the space the generator expects.

4. **Structural targets.** For every image I run MiDaS (DPT-Hybrid, through `controlnet_aux`) to get a depth map, downsampled to 64 x 64. The "silhouette" target is just that depth map thresholded at its own median, so it's a binary near/far mask rather than a real object segmentation. I'm calling it silhouette for short but it isn't one.

5. **Three structural variants**, each with its own ridge regression from brain data to a 64 x 64 map:
   - **Depth:** predict the continuous depth map from all 37,984 vertices.
   - **Silhouette:** predict the thresholded binary map from all 37,984 vertices.
   - **ROI-restricted:** train three separate depth regressions, one on early visual vertices, one on mid-level, one on late (using the NSD `streams` labels), then average the three predicted maps. Note that this predicts the *same target* as the depth variant. What changes is which brain vertices each regression is allowed to see. It is not a different kind of structural signal.

6. **Putting structure and semantics together.** The predicted structural map is turned into a 224 x 224 RGB image and pushed through the same CLIP image encoder, which gives a "structural embedding" in the same 768-d space. Then it's a plain linear blend:

   ```python
   combined = (1 - 0.3) * semantic_embed + 0.3 * structural_embed
   ```

   No normalization before or after. That vector goes straight into the pipeline as `image_embeds`.

7. **Generation.** `StableUnCLIPImg2ImgPipeline` from `diffusers`, fp16, 30 denoising steps, everything else at defaults. The checkpoint I actually used is `diffusers/stable-diffusion-2-1-unclip-i2i-l`. (I tried `stabilityai/stable-diffusion-2-1-unclip-small` first and got an authentication error in my Colab session that I never fully tracked down, so I used the other one.) The baseline is the same call with the semantic embedding alone.

8. **Evaluation.** Three metrics, computed per image against the ground-truth stimulus:
   - PixCorr: Pearson correlation of pixels after resizing both images to 256 x 256
   - SSIM: on 256 x 256 grayscale versions
   - CLIP distance: 1 minus cosine similarity of the two images' CLIP embeddings

   Then paired t-tests and a 10,000-resample bootstrap on the per-image differences versus the baseline.

## Getting the data

The data is not in this repo and I can't redistribute it. NSD needs you to fill in the access form and accept the terms at [naturalscenesdataset.org](https://naturalscenesdataset.org) first. Read those terms before putting anything derived from the data anywhere public.

Once you have access, everything is on a public S3 bucket and I used the AWS CLI with no credentials:

```bash
pip install awscli

# betas for subject 1, sessions 1-5 (about 4.6 GB)
aws s3 sync s3://natural-scenes-dataset/nsddata_betas/ppdata/subj01/fsaverage/betas_fithrf_GLMdenoise_RR/ ./data/betas \
  --no-sign-request --exclude "*" --include "*session0[1-5]*"

# the stimulus images, one big HDF5 file (about 37 GB, plan your disk space)
aws s3 sync s3://natural-scenes-dataset/nsddata_stimuli/stimuli/nsd/ ./data/stimuli --no-sign-request

# trial-to-image mapping
aws s3 sync s3://natural-scenes-dataset/nsddata/experiments/nsd/ ./data/nsd_experiment_info \
  --no-sign-request --exclude "*" --include "*.mat" --include "*.tsv" --include "*.csv"

# ROI masks (nsdgeneral and streams)
aws s3 cp s3://natural-scenes-dataset/nsddata/freesurfer/fsaverage/label/ ./data/rois \
  --recursive --no-sign-request --exclude "*" --include "*nsdgeneral*" --include "*streams*"
```

The 37 GB stimulus file is only needed once. I pulled out the 2,492 images subject 1 actually saw (the `imgBrick` array, indexed by `nsdId`) and saved them as small JPGs, then never touched the big file again.

For the trial mapping, `nsd_stim_info_merged.csv` has `subject1_rep0`, `subject1_rep1` and `subject1_rep2` columns giving the trial number of each presentation. Keeping trials 1 to 3,750 gives you the five sessions.

The `streams` labels: 1 early, 2 midventral, 3 midlateral, 4 midparietal, 5 ventral, 6 lateral, 7 parietal. I grouped early = {1}, mid = {2, 3, 4}, late = {5, 6, 7}. Inside the `nsdgeneral` mask that's 10,471 / 6,188 / 21,192 vertices.

## Environment

I ran everything on free Colab with a T4 GPU. If you try the same, learn from my pain: the `diffusers` / `transformers` / `huggingface_hub` versions matter a lot, and letting pip pick the latest of everything broke the pipeline repeatedly (import errors on missing constants, a `torchao` conflict, and others). This combination worked:

```bash
pip install "diffusers==0.31.0" "transformers==4.46.3" "tokenizers==0.20.3" \
            "huggingface_hub==0.26.2" "accelerate==1.1.1" "safetensors==0.4.5"
pip install nibabel h5py scikit-image scikit-learn scipy pandas controlnet-aux
```

Don't use `-U` on those. If you get weird import errors on Colab, a fully fresh runtime (Disconnect and delete runtime, not just restart) fixed it for me more than once.

Memory is the other gotcha. Loading the betas the obvious way (float64, concatenating as you go) ran out of RAM on the free tier. I pre-allocated one float32 array of shape (3750, 327684) and filled it session by session, which came to about 4.9 GB. After applying the `nsdgeneral` mask the array is (3750, 37984).

## Running it

The notebook follows the same order as the list above. Roughly:

1. Download the data (above) and extract the 2,492 stimulus images to JPGs.
2. Build the trial table and the by-image train/test split.
3. Load the betas, apply the `nsdgeneral` mask, save the processed arrays.
4. Encode all images with the unCLIP pipeline's CLIP image encoder (semantic targets).
5. Compute the 64 x 64 depth and thresholded-silhouette targets with MiDaS.
6. Fit the ridge regressions (semantic, silhouette, depth, and the three ROI-restricted ones).
7. Generate the four sets of reconstructions for the 309 test images.
8. Compute per-image metrics, then the paired statistics.

Generation is the slow part. It was about 12 seconds per image on the T4, and 309 images x 4 conditions is 1,236 images, which took a few hours in total. The loop skips any file that already exists, so if Colab disconnects (it did, more than once) you can just rerun the cell and it picks up where it stopped. I'd save everything to Google Drive as you go, because the VM's local disk disappears when the session ends.

## What's in the results file

`results/comparison_metrics_full309.csv` has one row per (condition, test image), so 1,236 rows plus a header:

```
condition,nsdId,pixcorr,ssim,clip_dist
```

Conditions are `baseline`, `silhouette`, `depth`, `roi`. If you want to redo the statistics yourself you only need this file. It contains image IDs and scores only, no images and no brain data.

## Things you should know before trusting this

I'd rather say these up front than have you find them.

- **One subject, five sessions.** Nothing here says anything about other people's brains. NSD has eight subjects and 40 sessions each. I used a small slice to fit on free compute.
- **No fixed random seed.** Diffusion sampling is random and I didn't match seeds across the four conditions. Some of the per-image differences could be sampling noise rather than the conditioning signal. The paired tests over 309 images average a lot of that out, but this is the first thing I'd fix.
- **The ROI result isn't proven to be about the visual hierarchy.** That variant averages three regressions, so it may win just because it's an ensemble (or because of the extra regularization), not because early/mid/late areas matter. The control that would settle it, three regressions on *random* vertex partitions, hasn't been run.
- **The structural signal goes through CLIP.** I encode the depth or mask image with a semantic vision encoder and blend that embedding with the semantic one. That's an unusual way to carry spatial information, and the blend isn't normalized, so the relative scale of the two embeddings affects how much the structural part counts. It's a different thing from ControlNet-style conditioning, which constrains the layout directly. I never measured how good the predicted depth maps were (for example the correlation between predicted and true depth), so I can't say how much of the result comes from the brain-to-depth step versus the conditioning step.
- **The test set is my own.** It's the set of images shown three times within the first five sessions, not the standard NSD shared test set, and I only report one semantic metric. Published papers use a fuller set of metrics (AlexNet, Inception, EfficientNet, SwAV and so on). So my numbers aren't comparable to theirs, only to each other.
- **Different generator than Brain-Diffuser.** I swapped in Stable Diffusion unCLIP because Versatile Diffusion was too heavy and fiddly for free Colab. I haven't tested whether the ranking of the three variants holds on another backbone.
- **"Silhouette" is a thresholded depth map**, not an object mask from a segmentation model.

## Repo layout

```
.
├── README.md
├── notebook/              # the pipeline, in the order described above
├── results/
│   └── comparison_metrics_full309.csv
└── LICENSE
```

Not included, on purpose: the NSD brain data, the NSD stimulus images, and the generated reconstructions.

## Citing

If you use the dataset, cite the NSD paper:

> Allen, E. J., St-Yves, G., Wu, Y., et al. (2022). A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence. *Nature Neuroscience*, 25, 116-126.

If this project is useful to you, the paper is on Zenodo:

```bibtex
@misc{structural_guidance_fmri,
  title  = {Depth-Derived Masking versus Continuous Depth versus Hierarchy-Restricted Depth Prediction for Structural Guidance in fMRI-to-Image Reconstruction},
  author = {<your name>},
  year   = {2026},
  doi    = {<zenodo doi>},
  note   = {Preprint}
}
```

## Acknowledgments

Thanks to the NSD team for releasing the data openly. The pipeline idea comes from the Brain-Diffuser and MindEye line of work, and the closest prior work on adding structure is CMVDM. I used Claude (Anthropic) to help with code and with writing during this project.

## License

Code is under the MIT License. The paper text is CC BY 4.0 on Zenodo. Neither covers the NSD data, which has its own terms.
