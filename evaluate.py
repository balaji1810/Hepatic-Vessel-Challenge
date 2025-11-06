import yaml
import argparse
import torch
from pathlib import Path
from tqdm import tqdm
from monai.inferers import sliding_window_inference
from monai.transforms import Compose, Activations, AsDiscrete

from models import create_unet3d
from data import HepaticVesselDataset, get_val_transforms
from utils import MetricCalculator


def evaluate_model(config, checkpoint_path):
    device = torch.device(f"cuda:{config['system']['gpu_id']}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = create_unet3d(config).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    dataset = HepaticVesselDataset(config)
    val_loader = dataset.get_val_loader(get_val_transforms(config))
    
    metric_calculator = MetricCalculator(num_classes=config['model']['out_channels'])
    
    post_pred = Compose([
        Activations(softmax=True),
        AsDiscrete(argmax=True, to_onehot=config['model']['out_channels'])
    ])
    post_label = Compose([
        AsDiscrete(to_onehot=config['model']['out_channels'])
    ])
    
    all_metrics = []
    
    with torch.no_grad():
        for batch_data in tqdm(val_loader, desc="Evaluating"):
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            
            roi_size = config['inference']['sliding_window']['roi_size']
            overlap = config['inference']['sliding_window']['overlap']
            
            outputs = sliding_window_inference(inputs, roi_size, 1, model, overlap=overlap)
            
            output_onehot = post_pred(outputs[0].unsqueeze(0))
            label_onehot = post_label(labels[0].unsqueeze(0))
            
            metrics = metric_calculator.dice_score(output_onehot, label_onehot)
            all_metrics.append(metrics)
    
    avg_metrics = {}
    for key in all_metrics[0].keys():
        avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
    
    print("\nEvaluation Results:")
    for key, value in avg_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    return avg_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    evaluate_model(config, args.checkpoint)


if __name__ == "__main__":
    main()
