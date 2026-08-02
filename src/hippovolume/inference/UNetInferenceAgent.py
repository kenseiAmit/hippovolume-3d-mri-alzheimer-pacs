"""
Contains class that runs inferencing
"""
import torch
import torch.nn.functional as F
import numpy as np

from networks.RecursiveUNet import UNet

from utils.utils import med_reshape

class UNetInferenceAgent:
    """
    Stores model and parameters and some methods to handle inferencing
    """
    def __init__(self, parameter_file_path='', model=None, device="cpu", patch_size=64):

        self.model = model
        self.patch_size = patch_size
        self.device = device

        if model is None:
            self.model = UNet(num_classes=3)

        if parameter_file_path:
            self.model.load_state_dict(torch.load(parameter_file_path, map_location=self.device))

        self.model.to(device)

    def single_volume_inference_unpadded(self, volume):
        """
        Runs inference on a single volume of arbitrary patch size,
        padding it to the conformant size first

        Arguments:
            volume {Numpy array} -- 3D array representing the volume

        Returns:
            3D NumPy array with prediction mask
        """
        orig_shape = volume.shape
        vol = volume.astype(np.single)
        v_min, v_max = np.min(vol), np.max(vol)
        if v_max > v_min:
            vol = (vol - v_min) / (v_max - v_min)
        else:
            vol = np.zeros_like(vol, dtype=np.single)
        padded_vol = med_reshape(vol, (orig_shape[0], self.patch_size, self.patch_size))
        pred_padded = self.single_volume_inference(padded_vol)
        return pred_padded[:orig_shape[0], :orig_shape[1], :orig_shape[2]]

    def single_volume_inference(self, volume):
        """
        Runs inference on a single volume of conformant patch size

        Arguments:
            volume {Numpy array} -- 3D array representing the volume

        Returns:
            3D NumPy array with prediction mask
        """
        self.model.eval()

        # Idempotent min-max normalization so raw DICOM volumes in Section 3
        # match the [0, 1] scale used during training
        vol = volume.astype(np.single)
        v_min, v_max = np.min(vol), np.max(vol)
        if v_max > v_min:
            vol = (vol - v_min) / (v_max - v_min)
        else:
            vol = np.zeros_like(vol, dtype=np.single)

        # Assuming volume is a numpy array of shape [X,Y,Z] and we need to slice X axis
        slices = np.zeros(vol.shape, dtype=np.uint8)

        # TASK: Write code that will create mask for each slice across the X (0th) dimension. After 
        # that, put all slices into a 3D Numpy array. You can verify if your method is 
        # correct by running it on one of the volumes in your training set and comparing 
        # with the label in 3D Slicer.
        with torch.no_grad():
            for slc_idx in range(vol.shape[0]):
                slc_tensor = torch.from_numpy(vol[slc_idx, None, None, :, :]).to(self.device)
                pred = self.model(slc_tensor)
                pred_mask = torch.argmax(F.softmax(pred, dim=1), dim=1).squeeze(0).cpu().numpy()
                slices[slc_idx] = pred_mask

        return slices
