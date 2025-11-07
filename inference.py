import yaml
import argparse
import torch
from pathlib import Path
from monai.inferers import sliding_window_inference
from monai.transforms import Compose, Activations, AsDiscrete, LoadImaged, EnsureChannelFirstd
import nibabel as nib

from models import create_unet3d


def get_test_transforms(config):
    from data.transforms import get_val_transforms
    return get_val_transforms(config)


def predict_single(model, image_path, config, device):
    transforms = get_test_transforms(config)
    data = {"image": str(image_path)}
    
    transformed_data = transforms(data)
    image = transformed_data["image"].unsqueeze(0).to(device)
    
    roi_size = config['inference']['sliding_window']['roi_size']
    overlap = config['inference']['sliding_window']['overlap']
    
    with torch.no_grad():
        output = sliding_window_inference(image, roi_size, 1, model, overlap=overlap)
        
        post_pred = Compose([
            Activations(softmax=True),
            AsDiscrete(argmax=True)
        ])
        pred = post_pred(output[0]).cpu().numpy()
    
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device(f"cuda:{config['system']['gpu_id']}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = create_unet3d(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    input_path = Path(args.input)
    if input_path.is_file():
        print(f"Processing: {input_path.name}")
        prediction = predict_single(model, input_path, config, device)
        
        output_path = output_dir / input_path.name
        
        ref_img = nib.load(str(input_path))
        pred_img = nib.Nifti1Image(prediction.astype('uint8'), ref_img.affine, ref_img.header)
        nib.save(pred_img, str(output_path))
        
        print(f"Saved prediction to: {output_path}")
    else:
        print("Batch processing not yet implemented")


if __name__ == "__main__":
    main()
