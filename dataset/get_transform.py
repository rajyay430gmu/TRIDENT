import torch
from PIL import Image
import numpy as np
import torchvision.transforms as transforms
import augly.audio as audaugs

IMAGENET_PIXEL_MEAN = [123.675, 116.280, 103.530] 
IMAGENET_PIXEL_STD = [58.395, 57.12, 57.375]

def salt_and_pepper_noise(image, salt_vs_pepper=0.5, amount=0.01):
    """Applies salt and pepper noise to a tensor image.

    This function takes a PyTorch tensor, converts it to a NumPy array, adds
    salt (white pixels) and pepper (black pixels) noise, and then converts it
    back to a tensor.

    Args:
        image (torch.Tensor): The input image tensor to be augmented.
        salt_vs_pepper (float, optional): The ratio of salt to pepper noise.
            Defaults to 0.5.
        amount (float, optional): The proportion of image pixels to replace
            with noise. Defaults to 0.01.

    Returns:
        torch.Tensor: The image tensor with salt and pepper noise.
    """
    img_array = image.numpy()
    num_salt = np.ceil(amount * img_array.size * salt_vs_pepper)
    num_pepper = np.ceil(amount * img_array.size * (1. - salt_vs_pepper))

    coords = [np.random.randint(0, i - 1, int(num_salt))
              for i in img_array.shape]
    img_array[coords[0], coords[1], :] = 1

    coords = [np.random.randint(0, i - 1, int(num_pepper))
              for i in img_array.shape]
    img_array[coords[0], coords[1], :] = 0

    return torch.from_numpy(img_array)
    
def get_audio_transform(args, is_training):
    """Constructs a set of audio transformations for training or testing.

    For training, this function currently returns an identity transform (no
    augmentation). For testing, it applies a series of augmentations from the
    `augly` library, including background noise, harmonic distortion, and others.

    Args:
        args (argparse.Namespace): Command-line arguments (currently unused).
        is_training (bool): If True, returns the training transform; otherwise,
            returns the testing transform.

    Returns:
        callable: A transform function that takes a waveform and sample rate
                  and returns the transformed versions.
    """
    if is_training:
        return lambda waveform, sr: (waveform, sr)  # No augmentations
    else:
        return audaugs.Compose([
            audaugs.AddBackgroundNoise(),
            audaugs.Harmonic(),
            audaugs.OneOf([
                audaugs.PitchShift(),
                audaugs.Clicks(),
                audaugs.ToMono(),
                audaugs.ChangeVolume(volume_db=10.0, p=0.5)
            ]),
        ])

def get_img_transform(args, is_training):
    """Constructs a set of image transformations for video frames.

    This function creates a pipeline of transformations using `torchvision.transforms`.
    For training, it resizes the image. For testing, it applies a more extensive
    set of augmentations, including flips, rotations, color jitter, blur, and
    salt and pepper noise.

    Args:
        args (argparse.Namespace): Command-line arguments specifying crop size,
            scale size, and interpolation method.
        is_training (bool): If True, returns the training transform pipeline;
            otherwise, returns the testing transform pipeline.

    Returns:
        torchvision.transforms.Compose: A composed pipeline of image
                                        transformations.
    """
    train_crop_size = getattr(args, 'train_crop_size', args.crop_size)
    test_scale = getattr(args, 'test_scale', args.scale_size)
    test_crop_size = getattr(args, 'test_crop_size', args.crop_size)

    interpolation = Image.BICUBIC
    if getattr(args, 'interpolation', None) and  args.interpolation == 'bilinear':
        interpolation = Image.BILINEAR 
    
    normalize = get_normalize()

    if is_training:
        ret = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize(train_crop_size, interpolation=interpolation),
            ]
        )
    else:
        ret = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize(test_crop_size, interpolation=interpolation),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.4, contrast=0.4),
                transforms.GaussianBlur(3),
                lambda x: salt_and_pepper_noise(x, salt_vs_pepper=0.45, amount=0.02),
            ]
        )
    return ret

def get_rf_transform(args, is_training, augment='default'):
    """Constructs a set of image transformations for RF spectrograms.

    This function creates a simple pipeline that resizes the spectrogram image
    and converts it to a tensor. It does not apply augmentations by default.

    Args:
        args (argparse.Namespace): Command-line arguments specifying crop size
            and interpolation method.
        is_training (bool): If True, uses training crop size; otherwise, uses
            testing crop size.
        augment (str, optional): The augmentation strategy to use. Currently
            unused. Defaults to 'default'.

    Returns:
        torchvision.transforms.Compose: A composed pipeline of image
                                        transformations.
    """
    train_crop_size = getattr(args, 'train_crop_size', args.crop_size)
    test_scale = getattr(args, 'test_scale', args.scale_size)
    test_crop_size = getattr(args, 'test_crop_size', args.crop_size)
    interpolation = Image.BICUBIC
    
    if getattr(args, 'interpolation', None) and  args.interpolation == 'bilinear':
        interpolation = Image.BILINEAR 
    
    if is_training:
        ret = transforms.Compose(
            [
                transforms.Resize(train_crop_size, interpolation=interpolation),
                transforms.ToTensor(),
            ]
        )
    else:
        ret = transforms.Compose(
            [
                transforms.Resize(test_crop_size, interpolation=interpolation),
                transforms.ToTensor(),
            ]
        )
    return ret

def get_normalize():
    """Creates a normalization transform for image tensors.

    The transform uses the standard ImageNet pixel mean and standard deviation.

    Returns:
        torchvision.transforms.Normalize: A normalization transform.
    """
    normalize = transforms.Normalize(
        mean=torch.Tensor(IMAGENET_PIXEL_MEAN) / 255.0,
        std=torch.Tensor(IMAGENET_PIXEL_STD) / 255.0,
    )
    return normalize
