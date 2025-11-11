import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from PIL import Image
import numpy as np

class StyleTransfer:
    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        self.cnn = models.vgg19(pretrained=True).features.to(self.device).eval()
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        self.denormalize = transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.255]
        )
        
        # Layers for style and content
        self.content_layers = ['conv_4']
        self.style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']
        
    def load_image(self, image_path, size=None):
        image = Image.open(image_path).convert('RGB')
        if size is not None:
            image = image.resize((size, size), Image.LANCZOS)
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            self.normalize
        ])
        
        image = transform(image).unsqueeze(0).to(self.device)
        return image
    
    def get_features(self, x):
        features = {}
        for name, layer in self.cnn._modules.items():
            x = layer(x)
            if name in {'0', '5', '10', '19', '28'}:  # ReLU layers
                features[f'conv_{len(features) + 1}'] = x
        return features
    
    def gram_matrix(self, tensor):
        _, d, h, w = tensor.size()
        features = tensor.view(d, h * w)
        G = torch.mm(features, features.t())
        return G.div(d * h * w)
    
    def transfer_style(self, content_path, style_path, output_path, 
                      num_steps=300, content_weight=1, style_weight=1e6):
        # Load images
        content = self.load_image(content_path, 512)
        style = self.load_image(style_path, 512)
        
        # Initialize output image as content image with requires_grad
        input_img = content.clone().requires_grad_(True)
        
        # Get features (detach to prevent gradients)
        with torch.no_grad():
            content_features = self.get_features(content)
            style_features = self.get_features(style)
            
            # Calculate style grams (pre-compute once)
            style_grams = {}
            for layer in style_features:
                style_grams[layer] = self.gram_matrix(style_features[layer]).detach()
        
        # Use Adam optimizer for more stable training
        optimizer = optim.Adam([input_img.requires_grad_(True)], lr=0.05)
        
        print('Optimizing...')
        
        for step in range(num_steps):
            # Clamp values to [0,1]
            input_img.data.clamp_(0, 1)
            
            # Zero the gradients
            optimizer.zero_grad()
            
            # Get features for current image
            features = self.get_features(input_img)
            
            # Content loss
            content_loss = 0
            for layer in self.content_layers:
                content_loss += torch.mean((features[layer] - content_features[layer].detach()) ** 2)
            
            # Style loss
            style_loss = 0
            for layer in self.style_layers:
                target_gram = style_grams[layer]
                input_gram = self.gram_matrix(features[layer])
                style_loss += torch.mean((input_gram - target_gram) ** 2)
            
            # Total loss - fixed the style_weight multiplication
            loss = content_weight * content_loss + style_weight * style_loss
            
            # Backward pass
            loss.backward()
            
            # Update image
            optimizer.step()
            
            if step % 50 == 0 or step == num_steps - 1:
                print(f"Step {step}:")
                print(f"Content loss: {content_loss.item():.4f}")
                print(f"Style loss: {style_loss.item():.4f}")
                print(f"Total loss: {loss.item():.4f}")
                print("-" * 30)
        
        # Save the output
        with torch.no_grad():
            output = input_img.squeeze(0)
            output = self.denormalize(output).clamp_(0, 1)
            output = transforms.ToPILImage()(output.cpu())
            output.save(output_path)
        
        return output_path
