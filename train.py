import yaml
import torch
from tqdm import tqdm

from models import UNet3D
from data import HepaticVesselDataset, get_train_transforms, get_val_transforms
from utils import DiceCELoss


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    epoch_loss = 0
    
    for batch_data in tqdm(train_loader, desc="Training"):
        inputs = batch_data["image"].to(device)
        labels = batch_data["label"].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    return epoch_loss / len(train_loader)


def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0
    
    with torch.no_grad():
        for batch_data in tqdm(val_loader, desc="Validation"):
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
    
    return val_loss / len(val_loader)


def main():
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = UNet3D(
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels']
    ).to(device)
    
    dataset = HepaticVesselDataset(config)
    train_loader = dataset.get_train_loader(get_train_transforms(config))
    val_loader = dataset.get_val_loader(get_val_transforms(config))
    
    criterion = DiceCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    num_epochs = config['training']['num_epochs']
    
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if epoch % 10 == 0:
            torch.save(model.state_dict(), f"model_epoch_{epoch}.pth")
            print(f"Model saved at epoch {epoch}")


if __name__ == "__main__":
    main()
