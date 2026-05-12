Documentation(?):

I first tried the DeepLabV3_ResNet50 model to mask the chameleons in the objects because it was integrated into pytorch.
The results were okay but not great.

To fix this I tried the RBMG 2.0 model from hugging face which worked a lot better. 
The masks are clear and most of the chameleons are well defined. I included the result pictures as well, because they are nice to look at.

They both struggled with one of the images, but I don't really know why.

For the implementation I looked at the huggingface usage documentation for the RBMG 2.0 model. 
From there I adapted it to the task to evaluate 5 images.
I did the same with the DeepLab model and the pytorch documentation.

Dataset: American chameleon Image Classification Dataset: https://images.cv/dataset/american_chameleon-image-classification-dataset
