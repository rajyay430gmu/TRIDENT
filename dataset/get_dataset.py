import os
import re
import librosa
import torch
import argparse
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from dataset.get_transform import get_img_transform, get_rf_transform, get_audio_transform

# Helper function for sorting numerically
def numerical_sort(value):
    """Sorts strings containing numbers in a natural, numerical order.

    For example, "scenario10" will come after "scenario2".

    Args:
        value (str): The string to be sorted.

    Returns:
        list: A list of string and integer parts, suitable for use as a
              sorting key.
    """
    parts = re.split('(\d+)', value)
    parts[1::2] = map(int, parts[1::2])
    return parts

# Dataset class
class DroneFusionDataset(Dataset):
    """A PyTorch Dataset for loading and processing tri-modal drone data.

    This class handles the synchronized loading of audio, video, and RF data
    segments from the TRIDENT dataset. It divides each 10-second recording
    into smaller segments and gathers the corresponding data from each modality.

    Attributes:
        audio_root (str): Root directory for the audio data.
        video_root (str): Root directory for the video data.
        rf_root (str): Root directory for the RF spectrogram data.
        dataset_type (str): The type of dataset, either 'train' or 'test'.
        transform (dict): A dictionary of data augmentation transforms for
            'audio', 'video', and 'rf' modalities.
        n_mfcc (int): The number of MFCCs to compute for audio features.
        n_fft (int): The FFT window size for STFT.
        hop_length (int): The hop length for STFT.
        sample_rate (int): The target sample rate for audio.
        duration (int): The total duration of the original audio files.
        segment_length (float): The duration of each segment to be loaded.
        samples (list): A list of dictionaries, where each dictionary
            represents a data sample.
    """
    def __init__(self, audio_root, video_root, rf_root, dataset_type='Train', transform=None, n_mfcc=40, n_fft=2048, hop_length=512, sample_rate=44100, duration=10, segment_length=0.25):
        """Initializes the DroneFusionDataset.

        Args:
            audio_root (str): The root directory for audio files.
            video_root (str): The root directory for video frame images.
            rf_root (str): The root directory for RF spectrogram images.
            dataset_type (str, optional): Type of dataset, 'Train' or 'Test'.
                Defaults to 'Train'.
            transform (dict, optional): A dictionary of transforms for 'audio',
                'video', and 'rf'. Defaults to None.
            n_mfcc (int, optional): Number of MFCCs to compute. Defaults to 40.
            n_fft (int, optional): FFT window size. Defaults to 2048.
            hop_length (int, optional): Hop length for STFT. Defaults to 512.
            sample_rate (int, optional): Target audio sample rate. Defaults to 44100.
            duration (int, optional): Duration of source recordings in seconds.
                Defaults to 10.
            segment_length (float, optional): Length of each data segment in
                seconds. Defaults to 0.25.
        """
        self.audio_root = audio_root
        self.video_root = video_root
        self.rf_root = rf_root
        self.dataset_type = dataset_type.lower()
        self.transform = transform
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sample_rate = sample_rate
        self.duration = duration
        self.segment_length = segment_length  # Length of each segment in seconds
        self.samples = self._load_samples()

    def _load_samples(self):
        """Scans the dataset directories and creates a list of data samples.

        This method builds a manifest of all available data segments. Each
        sample corresponds to a specific time segment and contains paths to the
        relevant audio file, video frames, and RF frames, along with the label.

        Returns:
            list[dict]: A list of sample dictionaries, each containing file
                        paths and metadata for one segment.
        """
        samples = []
        categories = ['Drone', 'Background']
        video_folder_name = 'Images_Extracted' if self.dataset_type == 'train' else 'Images'
        rf_folder_name = 'Images_Spectrograms' if self.dataset_type == 'train' else 'Images'

        for category in categories:
            audio_category_path = os.path.join(self.audio_root, category)
            video_category_path = os.path.join(self.video_root, category)
            rf_category_path = os.path.join(self.rf_root, category)

            scenarios = sorted(os.listdir(audio_category_path), key=numerical_sort)
            for scenario in scenarios:
                audio_scenario_path = os.path.join(audio_category_path, scenario)
                video_scenario_path = os.path.join(video_category_path, scenario, video_folder_name)
                rf_scenario_path = os.path.join(rf_category_path, scenario, rf_folder_name)

                audio_files = sorted([f for f in os.listdir(audio_scenario_path) if f.endswith('.wav')], key=numerical_sort)
                for audio_file in audio_files:
                    audio_file_number = re.findall('\d+', audio_file)[0]
                    audio_path = os.path.join(audio_scenario_path, audio_file)
                    label = 0 if category == "Drone" else 1

                    num_segments = int(self.duration / self.segment_length)

                    for segment in range(num_segments):
                        start_time = segment * self.segment_length
                        end_time = (segment + 1) * self.segment_length

                        # Calculate frame start and end times for video and RF
                        video_frame_start = int(start_time * 28) + 1
                        video_frame_end = int(end_time * 28)

                        # 4 frames per second for RF
                        rf_frame_start = int(start_time * 4) + 1
                        rf_frame_end = int(end_time * 4)

                        # Ensure frame numbers are within valid range
                        video_frame_start = max(1, video_frame_start)
                        video_frame_end = min(video_frame_end, 300)  
                        rf_frame_start = max(1, rf_frame_start)
                        rf_frame_end = min(rf_frame_end, 40) 

                        video_frames = [os.path.join(video_scenario_path, f"{audio_file_number}_frame_{i}.jpg") for i in range(video_frame_start, video_frame_end + 1)]
                        rf_frames = [os.path.join(rf_scenario_path, f"{audio_file_number}_frame_{i}.jpg") for i in range(rf_frame_start, rf_frame_end + 1)]

                        samples.append({
                            'audio_path': audio_path,
                            'video_frame_paths': video_frames,
                            'video_sequence_label': label,
                            'rf_frame_paths': rf_frames,
                            'rf_sequence_label': label,
                            'label': label,
                            'start': start_time,
                            'end': end_time
                        })
        return samples

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Retrieves and preprocesses a single data sample.

        This method loads a segment of an audio file, the corresponding video
        frames, and RF frames. It then applies the necessary transformations
        and converts them into tensors.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            tuple: A tuple containing:
                - audio_tensor (torch.Tensor): The preprocessed audio MFCC tensor.
                - video_frames_tensor (torch.Tensor): A tensor of preprocessed
                  video frames.
                - rf_frames_tensor (torch.Tensor): A tensor of preprocessed
                  RF spectrogram frames.
                - label (int): The class label (0 for Drone, 1 for Background).
        """
        sample = self.samples[idx]
        waveform, sr = librosa.load(sample['audio_path'], sr=self.sample_rate, offset=sample['start'], duration=self.segment_length)
        
        # Apply audio-specific transformations
        if 'audio' in self.transform:
            waveform, sr = self.transform['audio'](waveform, sr)
            
        waveform = np.asfortranarray(waveform[::3])  # Consider if this decimation is necessary with shorter segments
        mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=self.n_mfcc, n_fft=self.n_fft, hop_length=self.hop_length)
        pad_width = max(0, self.n_mfcc - mfcc.shape[1])
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
        audio_tensor = torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)

        video_frames = [Image.open(path).convert("RGB") for path in sample['video_frame_paths']]
        # Apply video-specific transformations
        if 'video' in self.transform:
            video_frames_tensor = torch.stack([self.transform['video'](frame) for frame in video_frames]) if video_frames else torch.empty(0)
        else:
            video_frames_tensor = torch.empty(0)

        rf_frames = [Image.open(path).convert("RGB") for path in sample['rf_frame_paths']]
        # Apply RF-specific transformations
        if 'rf' in self.transform:
            rf_frames_tensor = torch.stack([self.transform['rf'](frame) for frame in rf_frames]) if rf_frames else torch.empty(0)
        else:
            rf_frames_tensor = torch.empty(0)

        return audio_tensor, video_frames_tensor, rf_frames_tensor, sample['label']

# DataLoader function
def get_loader(args, dataset, distributed=False, is_train=True):
    """Creates a PyTorch DataLoader for the given dataset.

    This function configures a DataLoader with support for distributed
    training and optional shuffling for the training set.

    Args:
        args (argparse.Namespace): Command-line arguments, including
            `batch_size`.
        dataset (Dataset): The PyTorch Dataset to load data from.
        distributed (bool, optional): Whether to use a DistributedSampler for
            distributed training. Defaults to False.
        is_train (bool, optional): Whether the loader is for training, which
            enables shuffling if not in distributed mode. Defaults to True.

    Returns:
        tuple: A tuple containing:
            - loader (torch.utils.data.DataLoader): The configured DataLoader.
            - sampler (torch.utils.data.distributed.DistributedSampler or None):
              The sampler used for distributed training, or None.
    """
    sampler = torch.utils.data.distributed.DistributedSampler(dataset) if distributed else None
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None) and is_train,
        sampler=sampler,
        drop_last=False,
        num_workers=1,
        pin_memory=True
    )
    return loader, sampler


# Main execution
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default=r"TRIDENT/Dataset")
    parser.add_argument("--distributed-train", action='store_true', help="Enable distributed training")
    parser.add_argument("--distributed-test", action='store_true', help="Enable distributed test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--scale-size", type=int, default=640)
    args = parser.parse_args()

    train_transform = {
        'audio': get_audio_transform(args, is_training=True),
        'video': get_img_transform(args, is_training=True),
        'rf': get_rf_transform(args, is_training=True)
    }
    test_transform = {
        'audio': get_audio_transform(args, is_training=True),
        'video': get_img_transform(args, is_training=True),
        'rf': get_rf_transform(args, is_training=True)
    }

    audio_root = os.path.join(args.dataset_dir, 'Audio')
    video_root = os.path.join(args.dataset_dir, 'Video')
    rf_root = os.path.join(args.dataset_dir, 'RF_Spectrograms')

    train_dataset = DroneFusionDataset(audio_root+'/Train', video_root+'/Train', rf_root+'/Train', dataset_type='Train', transform=train_transform)
    test_dataset = DroneFusionDataset(audio_root+'/Test', video_root+'/Test', rf_root+'/Test', dataset_type='Test', transform=test_transform)

    train_loader, train_sampler = get_loader(args, train_dataset, distributed=args.distributed_train, is_train=True)
    test_loader, test_sampler = get_loader(args, test_dataset, distributed=args.distributed_test, is_train=False)

    for audio, video, rf, label in train_loader:
        print("Train Loader:")
        print(audio.size(), video.size(), rf.size(), label.size())
        break

    for audio, video, rf, label in test_loader:
        print("Test Loader:")
        print(audio.size(), video.size(), rf.size(), label.size())
        break
