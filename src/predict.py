import torch
import pandas as pd
from tqdm import tqdm


def predict_test(model, test_loader, device):
    """对测试集进行预测并返回提交的DataFrame"""
    model.eval()
    predictions = []
    ids = []

    with torch.no_grad():
        for inputs, img_id in tqdm(test_loader, desc='Predicting'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            idx_to_class = {
                0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat',
                4: 'deer', 5: 'dog', 6: 'frog', 7: 'horse', 8: 'ship', 9: 'truck'
            }
            predicted_classes = [idx_to_class[idx.item()] for idx in predicted]

            predictions.extend(predicted_classes)
            ids.extend(img_id)

    submission_df = pd.DataFrame({
        'id': ids,
        'label': predictions
    })

    submission_df['id'] = submission_df['id'].astype(int)
    submission_df = submission_df.sort_values('id')

    return submission_df