## VEHICLE COLOR AND TYPE RECOGNIZTION  
---
### WHAT TO DO?  
This code is used to train a multi-classification neural network for vehicle type and color recognition using the VeRi dataset.

### HOW TO DO?
- NETWORK: The feature extraction layer using MobileNet v2, has two classifier heads for type and color classification.
- DATASET: Open source dataset: VeRi, download url: https://www.kaggle.com/datasets/abhyudaya12/veri-vehicle-re-identification-dataset  
  - TRAIN:  
     1. Environment: It is best to create a new conda environment.
      ```markdown
      python3.8
      torch  
      torchvision
      numpy
      pillow
      matplotlib
      ```
      2. Download dataset, unzip the tar, copy the  folder image_test and image_train to a new folder image(need to create at same directory).
      3. Run the train.py.
### RESULT  
HIGH ACCURACY AND LOW TIME USED.
~~~
50 epoch Accuray: 
color: 0.9532, type: 0.9277

~~~
<img src="./image/image.png" alt="示例图片" width="600"/>   


### REFERENCE
- Xinchen Liu, Wu Liu, Tao Mei, Huadong Ma: PROVID: Progressive and Multimodal Vehicle Reidentification for Large-Scale Urban Surveillance. IEEE Trans. Multimedia 20(3): 645-658 (2018)
- Xinchen Liu, Wu Liu, Tao Mei, Huadong Ma: A Deep Learning-Based Approach to Progressive Vehicle Re-identification for Urban Surveillance. ECCV (2) 2016: 869-884
- Xinchen Liu, Wu Liu, Huadong Ma, Huiyuan Fu: Large-scale vehicle re-identification in urban surveillance videos. ICME 2016: 1-6 
- https://learnopencv.com/multi-label-image-classification-with-pytorch/
