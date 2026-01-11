from rfdetr import RFDETRBase

def train():
    model = RFDETRBase()
    data_path = r"C:\project\rfdetr\dataset\test"
    output_path = r"C:\project\rfdetr\train_output"

    model.train(
        dataset_dir=data_path,
        epochs=10,
        batch_size=4,
        grad_accum_steps=4,
        lr=1e-4,
        output_dir=output_path
    )

if __name__ == "__main__":
    train()