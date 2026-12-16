# Crop Disease Classifier

Identify crop diseases from a single photo of a leaf. The app recognizes **38 classes** (diseases and healthy leaves) across **14 crops**, and the model runs entirely in your web browser, so photos never leave your device.

**CPE/AAI 595 Applied Machine Learning, Final Project.** Samah Keshiro and Luke Kowalsky.

- **Live app:** https://huggingface.co/spaces/samahk/Crop-Disease-Detector
- **Demo video:** https://drive.google.com/file/d/11axJHzG24aPdgshURugfwUuvFm-ZgvEr/view?usp=sharing

---

## The problem

Plant diseases caused by bacteria, viruses and fungi destroy a large share of crops every year. In Georgia alone, plant diseases cost an estimated $612 million in 2008, about 12% of the value of the state's crops ([BSPP](https://www.bspp.org.uk/the-true-impact-of-plant-diseases/)). Diseases spread fast, and many farmers and gardeners can't identify them early or get an expert to the field in time. Our goal is a fast, free first diagnosis from a phone photo.

## Our approach

1. **Clean, leak-proof data.**
   - We used PlantVillage (54,284 color images after cleaning) and removed exact duplicates by MD5 hash.
   - We embedded every image with ResNet-50 and linked images with cosine similarity above 0.95. That found 2,012 near-duplicate groups covering 28,868 images.
   - An ordinary stratified split put 823 of those groups across different splits (data leakage), so we split by group instead.
2. **Transfer learning.**
   - We compared a baseline CNN, ResNet-50 and MobileNet-V3 (ImageNet weights).
   - Training ran in two phases: the new classifier head for 3 epochs, then the last block at a 10x lower learning rate for 5 epochs.
   - Learning rates (1e-3 and 1e-4) were tuned on a 20% subset.
3. **Real-world testing.** ResNet-50 scored 98.8% on PlantVillage validation but only **6 of 19** on real leaf photos from the web, because every PlantVillage image has the same plain lab background.
4. **Closing the gap**, with each step measured:
   - test-time augmentation
   - robust augmentation (lighting, blur, crops)
   - background substitution (leaves pasted onto outdoor scenes)
   - **fine-tuning on [PlantDoc](https://www.kaggle.com/datasets/nirmalsankalana/plantdoc-dataset) real field photos**, with PlantDoc's classes mapped onto ours and PlantVillage images mixed in so no class is forgotten
5. **Deployment.** The final model is exported to ONNX and runs in the browser with ONNX Runtime Web. It's hosted as a static page, with no server.

![Model pipeline](docs/figures/pipeline.png)

## Results

**PlantVillage validation split (leak-proof):**

| Model        | Accuracy | Macro F1 | Parameters | Size    | Latency (T4, batch 1) |
| ------------ | -------- | -------- | ---------- | ------- | --------------------- |
| ResNet-50    | 98.77%   | 97.76%   | 23.6M      | 90.3 MB | 6.8 ms                |
| MobileNet-V3 | 96.39%   | 94.34%   | 4.3M       | 16.4 MB | 6.4 ms                |

**Real-world performance:**

| Model                                                    | Our 19 real-world photos       | PlantDoc test (252 field photos)   |
| -------------------------------------------------------- | ------------------------------ | ---------------------------------- |
| ResNet-50, standard augmentation                         | 6/19                           | 23.0% accuracy, 18.5% macro F1     |
| MobileNet-V3, standard augmentation                      | 6/19                           | n/a                                |
| + test-time augmentation                                 | no change                      | n/a                                |
| ResNet-50, robust augmentation                           | 8/19                           | n/a                                |
| ResNet-50, robust augmentation + background substitution | 8/19 (macro F1 31.4% vs 21.5%) | n/a                                |
| **ResNet-50 + PlantDoc fine-tuning (final)**             | **11/19**                      | **64.3% accuracy, 62.8% macro F1** |

PlantDoc fine-tuning nearly tripled accuracy on real field photos. PlantVillage accuracy dropped only slightly, from 99.4% to 96.9% as measured in the fine-tuning session.

**Remaining errors:**

- **On PlantVillage**, most confusions are between similar-looking diseases on the same crop, for example corn Northern leaf blight vs gray leaf spot, and tomato target spot vs spider mites.
- **Grad-CAM** shows that the model focuses on lesions and discolored areas of the leaf.

## Repository structure

```
├── crop_disease_classifier.ipynb   # full pipeline, with outputs from our Kaggle runs
├── requirements.txt
├── app/                            # the web app (deployed as a Hugging Face Static Space)
│   ├── index.html                  # page + in-browser inference with ONNX Runtime Web
│   ├── model.onnx                  # final fine-tuned ResNet-50 (~94 MB)
│   └── class_to_idx.json           # the 38 class names
├── data/real_world/                # our 19 real-world test photos (label is in the file name)
└── docs/figures/                   # pipeline and app architecture diagrams
```

## Using the app

Open the live link, upload a photo of a single leaf, and the app shows the top 3 diagnoses with confidence bars. The first visit downloads the model (about 94 MB). After that, each prediction takes about a second. Photos are never uploaded anywhere.

To run the app locally, serve the `app/` folder with any static web server, because opening `index.html` directly won't load the model:

```bash
cd app
python -m http.server 8000
# then open http://localhost:8000
```

![App architecture](docs/figures/app_architecture.png)

## Running the notebook

The notebook needs a GPU and internet access. PlantVillage, PlantDoc and the background scenes download automatically with `kagglehub`.

### Kaggle (recommended)

1. **Import the notebook.** Create a new notebook, then use **File → Import Notebook** and select `crop_disease_classifier.ipynb`.
2. **Session settings.** Choose a **GPU** accelerator (T4 or P100) and turn **Internet on**. This needs a phone-verified Kaggle account.
3. **Add the real-world photos.** Upload `data/real_world/` as a Kaggle dataset whose name starts with `real-world`, and attach it with **Add Input**.
4. **Optional: skip training.** Upload our trained `.pth` files as a Kaggle dataset whose name contains `aai595-models`, and attach it. The first cell copies them into the working folder, rebuilding any that Kaggle unpacked into folders.
5. **Run All.**

### Colab or locally

```bash
git clone https://github.com/samahkeshiro/Crop-Disease-Detection.git
cd Crop-Disease-Detection
pip install -r requirements.txt     # locally, install the CUDA build of PyTorch from pytorch.org first
jupyter notebook crop_disease_classifier.ipynb
```

In Colab, run `!git clone ...`, then `%cd YOUR-REPO`, then `!pip install -q -r requirements.txt`, and open the notebook from the repo folder. The real-world photos are read from `data/real_world/`.

### What trains and when

Every training step trains only if its checkpoint (`*_best.pth`) is missing:

- baseline CNN
- learning-rate sweep and full ResNet-50 / MobileNet-V3 runs
- robust augmentation
- background substitution
- PlantDoc fine-tuning

From scratch, the whole notebook takes several hours on a T4 GPU, mostly the sweep and the three full ResNet-50 runs. The 40-epoch overfitting sanity check is off by default (`RUN_SANITY_CHECK = False`).

The last cell exports `model.onnx` from `resnet50_plantdoc_ft_best.pth`.

### Deploying the web app

Create a **Static** Space on Hugging Face (Blank template) and upload `index.html`, `model.onnx` and `class_to_idx.json` from `app/`. It's live in about a minute.

## Dependencies

Listed in `requirements.txt`:

- **Machine learning:** PyTorch and torchvision, scikit-learn
- **Data and images:** NumPy, pandas, Pillow, OpenCV, SciPy, NetworkX, ImageHash
- **Plotting:** Matplotlib, seaborn
- **Utilities and datasets:** tqdm, kagglehub
- **Export:** ONNX and ONNX Runtime
- **Web app:** [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), loaded from a CDN with no install

## Datasets

| Dataset               | Use                                                                              | Source                                                                                                                                       |
| --------------------- | -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| PlantVillage          | Main training data (color images; `segmented` masks for background substitution) | [Kaggle: abdallahalidev/plantvillage-dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)                           |
| PlantDoc              | Real field photos for fine-tuning and testing                                    | [Kaggle: nirmalsankalana/plantdoc-dataset](https://www.kaggle.com/datasets/nirmalsankalana/plantdoc-dataset)                                 |
| Environmental Scenes  | Backgrounds for background substitution                                          | [Kaggle: hammadjavaid/environmental-scenes-images-dataset](https://www.kaggle.com/datasets/hammadjavaid/environmental-scenes-images-dataset) |
| Our real-world photos | 19 leaf photos collected from the web, used only for testing                     | `data/real_world/`                                                                                                                           |

## AI tools we used

- **Claude:**
  - project planning and milestones
  - writing and debugging larger parts of the pipeline
  - the real-world improvement code (background substitution, PlantDoc class mapping and fine-tuning)
  - moving training from Colab to Kaggle
  - the ONNX export and the in-browser web app
  - this documentation

  It also helped track down silent bugs. Missing test photos were being replaced with blank images, which made the model look like it scored 0%. A confusion-matrix crash happened because one class was missing from the validation split.

- **Gemini (in Google Colab):** inline code completion and quick debugging help while developing in Colab.

We ran and checked all code ourselves and verified every result. The AI tools sped up the work but did not replace our own testing.

## Limitations

- **Narrow coverage.** The model only knows 38 classes on 14 crops. A disease outside that list will still be labeled as one of them.
- **Field photos are harder.** Accuracy is 64% on PlantDoc vs about 97% on PlantVillage, so the app supports decisions and doesn't replace an agricultural expert.
- **Small personal test set.** Our real-world set of 19 photos is small. The 252-photo PlantDoc test split is the more reliable real-world measure.
- **Uneven split.** Near-duplicate linking is transitive, so one connected group grew to 22,454 images. That group had to stay inside a single split, so the leak-proof split ended up as 25,222 train / 3,576 validation / 25,486 test images instead of the intended 80/10/10. A stricter threshold, or capping group size, would give a more even split.
- **Large first download.** The first page load downloads about 94 MB, which can be slow on weak connections.

## References

- Hughes, D. P., & Salathé, M. (2015). _An open access repository of images on plant health to enable the development of mobile disease diagnostics._ arXiv:1511.08060.
- Singh, D., et al. (2020). _PlantDoc: A Dataset for Visual Plant Disease Detection._ CoDS-COMAD 2020.
- Jafar, A., Bibi, N., Naqvi, R. A., Sadeghi-Niaraki, A., & Jeong, D. (2024). _Revolutionizing agriculture with artificial intelligence: plant disease detection methods, applications, and their limitations._ Frontiers in Plant Science, 15:1356260.
- British Society for Plant Pathology. _The true impact of plant diseases._ https://www.bspp.org.uk/the-true-impact-of-plant-diseases/
