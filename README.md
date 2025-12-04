基于双路神经网络的滚动轴承故障诊断
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7b1a99c7581b4c049ad929304aeb07cc.png)

实际运行情况如图![二所示。](https://i-blog.csdnimg.cn/direct/0e84a9ac339f47e4861901542a5a722b.png)

融合了原始振动信号 和 二维信号时频图像 的多输入(多通道)故障诊断方法![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fcf583bcacd54547834f9d550735542e.png)


单路和双路都可

时频图像算法可选小波变换，短时傅里叶变换，马尔可夫变迁场，格拉姆角场，S变换，递归图等（预处理不提供）

数据集可选凯斯西储大学，东南大学，江南大学等等![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/53022a74d4e14de28963186e23c97c46.png)


使用 Pytorch和Tensorflow框架

构建一个基于双路神经网络的滚动轴承故障诊断系统。该系统将融合原始振动信号和二维时频图像进行多输入（多通道）故障诊断。使用PyTorch框架来实现这个模型，单路和双路两种模式都可

## 文字及内容代码仅供参考！

### 1. 数据准备

假设我们有一个滚动轴承振动信号数据集，其中包含正常和故障样本。数据集格式如下：

```
datasets/
└── case_western_reserve_university/
    ├── train/
    │   ├── normal/
    │   ├── outer_race_fault/
    │   ├── inner_race_fault/
    │   └── ball_fault/
    ├── val/
    │   ├── normal/
    │   ├── outer_race_fault/
    │   ├── inner_race_fault/
    │   └── ball_fault/
    └── test/
        ├── normal/
        ├── outer_race_fault/
        ├── inner_race_fault/
        └── ball_fault/
```

每个文件夹中包含多个`.npy`文件，每个文件是一个形状为 `(timesteps, features)` 的数组。同时，我们还需要生成相应的二维时频图像。

### 2. 完整代码实现

以下是完整的Python代码，包括数据加载、预处理、模型构建、训练和评估。您可以直接运行此代码。

#### 2.1 数据加载和预处理

```python
[<title="Data Loading and Preprocessing">]
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from keras.utils import to_categorical
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from scipy.signal import stft
import matplotlib.pyplot as plt

# Load data from .npy files
def load_data(data_dir, classes):
    X = []
    y = []
    
    for label, cls in enumerate(classes):
        class_dir = os.path.join(data_dir, cls)
        files = os.listdir(class_dir)
        for file in files:
            filepath = os.path.join(class_dir, file)
            data = np.load(filepath)
            X.append(data)
            y.append(label)
    
    X = np.array(X)
    y = np.array(y)
    
    return X, y

# Preprocess time-domain signals
def preprocess_signals(X_train, X_val, X_test):
    scaler = StandardScaler()
    n_timesteps, n_features = X_train.shape[1], X_train.shape[2]
    
    X_train = scaler.fit_transform(X_train.reshape(-1, n_features)).reshape(-1, n_timesteps, n_features)
    X_val = scaler.transform(X_val.reshape(-1, n_features)).reshape(-1, n_timesteps, n_features)
    X_test = scaler.transform(X_test.reshape(-1, n_features)).reshape(-1, n_timesteps, n_features)
    
    return X_train, X_val, X_test

# Generate STFT images from time-domain signals
def generate_stft_images(X):
    stft_images = []
    for signal in X:
        f, t, Zxx = stft(signal[:, 0], fs=1000, nperseg=256, noverlap=128)
        magnitude_spectrogram = np.abs(Zxx)
        normalized_image = (magnitude_spectrogram - np.min(magnitude_spectrogram)) / (np.max(magnitude_spectrogram) - np.min(magnitude_spectrogram))
        stft_images.append(normalized_image)
    return np.array(stft_images)

# Custom dataset class
class BearingDataset(Dataset):
    def __init__(self, X_signal, X_image, y, transform=None):
        self.X_signal = X_signal
        self.X_image = X_image
        self.y = y
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        signal = self.X_signal[idx]
        image = self.X_image[idx]
        label = self.y[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return signal, image, label

# Load and preprocess classification data
classes = ['normal', 'outer_race_fault', 'inner_race_fault', 'ball_fault']
data_dir = 'datasets/case_western_reserve_university'

X_train_class, y_train_class = load_data(os.path.join(data_dir, 'train'), classes)
X_val_class, y_val_class = load_data(os.path.join(data_dir, 'val'), classes)
X_test_class, y_test_class = load_data(os.path.join(data_dir, 'test'), classes)

y_train_class = to_categorical(y_train_class, num_classes=len(classes))
y_val_class = to_categorical(y_val_class, num_classes=len(classes))
y_test_class = to_categorical(y_test_class, num_classes=len(classes))

X_train_class, X_val_class, X_test_class = preprocess_signals(X_train_class, X_val_class, X_test_class)

# Generate STFT images
X_train_image = generate_stft_images(X_train_class)
X_val_image = generate_stft_images(X_val_class)
X_test_image = generate_stft_images(X_test_class)

# Create datasets and dataloaders
transform = transforms.Compose([
    transforms.ToTensor(),
])

train_dataset = BearingDataset(X_train_class, X_train_image, y_train_class, transform=transform)
val_dataset = BearingDataset(X_val_class, X_val_image, y_val_class, transform=transform)
test_dataset = BearingDataset(X_test_class, X_test_image, y_test_class, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
```

#### 2.2 模型构建

```python
[<title="Model Construction">]
import torch.nn as nn
import torch.nn.functional as F

# Single-channel CNN model
class SingleChannelCNN(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(SingleChannelCNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_shape[1], out_channels=64, kernel_size=5, padding=2)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(p=0.2)
        self.fc1 = nn.Linear(64 * (input_shape[0] // 2), 128)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Two-channel CNN + BiLSTM + Attention model
class DualChannelCNNBiLSTMAtt(nn.Module):
    def __init__(self, input_shape_signal, input_shape_image, num_classes):
        super(DualChannelCNNBiLSTMAtt, self).__init__()
        
        # Signal branch
        self.signal_conv1 = nn.Conv1d(in_channels=input_shape_signal[1], out_channels=64, kernel_size=5, padding=2)
        self.signal_pool = nn.MaxPool1d(kernel_size=2)
        self.signal_dropout = nn.Dropout(p=0.2)
        self.signal_lstm = nn.LSTM(input_size=64, hidden_size=64, bidirectional=True, batch_first=True)
        self.signal_attention = self.attention_3d_block
        
        # Image branch
        self.image_conv1 = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(5, 5), padding=2)
        self.image_pool = nn.MaxPool2d(kernel_size=(2, 2))
        self.image_dropout = nn.Dropout(p=0.2)
        self.image_flatten = nn.Flatten()
        self.image_fc1 = nn.Linear(64 * (input_shape_image[0] // 2) * (input_shape_image[1] // 2), 128)
        
        # Combined branch
        self.fc_combined1 = nn.Linear(128 * 2, 256)
        self.fc_combined2 = nn.Linear(256, num_classes)
    
    def attention_3d_block(self, inputs):
        # inputs.shape = (batch_size, seq_len, feature_dim)
        single_attention_vector = False
        attention_weights = F.tanh(self.dense(inputs))
        attention_weights = attention_weights.permute(0, 2, 1)
        attention_weights = F.softmax(attention_weights, dim=-1)
        context_vector = torch.bmm(attention_weights, inputs)
        if single_attention_vector:
            context_vector = context_vector.squeeze(1)
        else:
            context_vector = context_vector.permute(0, 2, 1)
        return context_vector
    
    def dense(self, inputs):
        return nn.Linear(inputs.shape[-1], 1)(inputs)
    
    def forward(self, signal, image):
        # Signal branch
        signal = self.signal_pool(F.relu(self.signal_conv1(signal)))
        signal = self.signal_dropout(signal)
        signal, _ = self.signal_lstm(signal)
        signal_att = self.signal_attention(signal)
        signal_flat = signal_att.view(signal_att.size(0), -1)
        
        # Image branch
        image = self.image_pool(F.relu(self.image_conv1(image.unsqueeze(1))))
        image = self.image_dropout(image)
        image_flat = self.image_flatten(image)
        image_out = F.relu(self.image_fc1(image_flat))
        
        # Combined branch
        combined = torch.cat((signal_flat, image_out), dim=1)
        combined = F.relu(self.fc_combined1(combined))
        combined = self.fc_combined2(combined)
        return combined

# Define models
input_shape_signal = X_train_class.shape[1:]
input_shape_image = X_train_image.shape[1:]

single_channel_cnn = SingleChannelCNN(input_shape_signal, num_classes)
dual_channel_cnn_bilstm_att = DualChannelCNNBiLSTMAtt(input_shape_signal, input_shape_image, num_classes)

print(single_channel_cnn)
print(dual_channel_cnn_bilstm_att)
```

#### 2.3 模型训练

```python
[<title="Model Training">]
import torch.optim as optim

# Function to train a model
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)
        
        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()   # Set model to evaluate mode
            
            running_loss = 0.0
            running_corrects = 0
            
            # Iterate over data.
            for signals, images, labels in train_loader if phase == 'train' else val_loader:
                signals = signals.float().to(device)
                images = images.float().to(device)
                labels = torch.tensor(labels.argmax(axis=1)).long().to(device)
                
                # Zero the parameter gradients
                optimizer.zero_grad()
                
                # Forward
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(signals, images)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    # Backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                
                # Statistics
                running_loss += loss.item() * signals.size(0)
                running_corrects += torch.sum(preds == labels.data)
            
            epoch_loss = running_loss / len(train_loader.dataset if phase == 'train' else val_loader.dataset)
            epoch_acc = running_corrects.double() / len(train_loader.dataset if phase == 'train' else val_loader.dataset)
            
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            # Deep copy the model
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
        
        print()
    
    print(f'Best val Acc: {best_acc:4f}')
    
    # Load best model weights
    model.load_state_dict(best_model_wts)
    return model

# Train single-channel CNN
criterion = nn.CrossEntropyLoss()
optimizer_single = optim.Adam(single_channel_cnn.parameters(), lr=0.001)

print("Training Single-Channel CNN...")
single_channel_cnn = train_model(single_channel_cnn, train_loader, val_loader, criterion, optimizer_single)

# Train dual-channel CNN + BiLSTM + Attention
optimizer_dual = optim.Adam(dual_channel_cnn_bilstm_att.parameters(), lr=0.001)

print("\nTraining Dual-Channel CNN + BiLSTM + Attention...")
dual_channel_cnn_bilstm_att = train_model(dual_channel_cnn_bilstm_att, train_loader, val_loader, criterion, optimizer_dual)
```

#### 2.4 结果可视化

```python
[<title="Result Visualization">]
import copy

# Evaluate models on test set
def evaluate_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    running_corrects = 0
    
    with torch.no_grad():
        for signals, images, labels in test_loader:
            signals = signals.float().to(device)
            images = images.float().to(device)
            labels = torch.tensor(labels.argmax(axis=1)).long().to(device)
            
            outputs = model(signals, images)
            _, preds = torch.max(outputs, 1)
            
            running_corrects += torch.sum(preds == labels.data)
    
    acc = running_corrects.double() / len(test_loader.dataset)
    print(f'Test Accuracy: {acc:.4f}')

# Evaluate single-channel CNN
print("Evaluating Single-Channel CNN...")
evaluate_model(single_channel_cnn, test_loader)

# Evaluate dual-channel CNN + BiLSTM + Attention
print("\nEvaluating Dual-Channel CNN + BiLSTM + Attention...")
evaluate_model(dual_channel_cnn_bilstm_att, test_loader)

# Plot example STFT images
plt.figure(figsize=(12, 4))
for i in range(4):
    plt.subplot(1, 4, i+1)
    plt.imshow(X_train_image[i], cmap='viridis')
    plt.title(classes[y_train_class[i].argmax()])
    plt.axis('off')

plt.show()
```

### 运行步骤

1. **确保数据集路径正确**：
   - 将您的数据集放在 `datasets/case_western_reserve_university` 目录下。
   - 确保 `.npy` 文件存在并且格式正确。

2. **安装必要的库**：
   - 确保您已经安装了所需的库，如 `numpy`, `pandas`, `torch`, `matplotlib`, `scipy` 等。
   - 您可以使用以下命令安装这些库：
     ```bash
     pip install numpy pandas torch matplotlib scipy scikit-learn
     ```

3. **运行代码**：
   - 直接运行上述完整的代码即可完成数据加载、预处理、模型构建、训练和评估。


