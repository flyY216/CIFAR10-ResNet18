import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_loaders
from model import CIFAR10ResNet
from train import train_model, plot_history
from predict import predict_test


def main():
    # 设置设备
    device = torch.device('cpu')
    print(f'Using device: {device}')

    # 加载数据
    train_loader, val_loader, test_loader = get_loaders(batch_size=128)

    # 初始化模型
    model = CIFAR10ResNet(num_classes=10).to(device)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 训练模型
    epochs = 50
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs
    )

    # 绘制训练历史
    plot_history(history)

    # 加载最佳模型进行预测
    model_path = "best_model.pth"
    model.load_state_dict(torch.load(model_path))

    # 生成预测结果
    submission_df = predict_test(model, test_loader, device)

    # 保存提交文件
    submission_path = "submission.csv"
    submission_df.to_csv(submission_path, index=False)
    print(f'Submission file saved: {submission_path}')


if __name__ == '__main__':
    main()