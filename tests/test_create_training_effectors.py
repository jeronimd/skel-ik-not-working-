from poser.dataset import BaseDataModule
from poser.model import ProtoResModel


def inspect_multiple_batches():
    """
    Loads several batches of real data and inspects the effector sampling
    for each one to observe the variation between batches.
    """
    print("--- Running Inspection for Multiple Batches ---")

    # --- Configuration ---
    num_batches_to_inspect = 30
    batch_size_for_test = 4
    # ---------------------

    # 1. Instantiate your model
    model = ProtoResModel()
    print("Model instantiated.")

    # 2. Set up the DataModule
    data_module = BaseDataModule(
        batch_size=batch_size_for_test,
        num_workers=0,
        persistent_workers=False
    )

    print("Setting up DataModule...")
    data_module.setup()
    print("DataModule setup complete.")

    # Get the training dataloader
    train_loader = data_module.train_dataloader()

    # 3. NEW: Loop through the dataloader for the desired number of batches
    print(f"\nWill inspect the next {num_batches_to_inspect} batches...")
    for batch_idx, real_batch in enumerate(train_loader):
        if batch_idx >= num_batches_to_inspect:
            break  # Stop after inspecting the desired number of batches

        print(f"\n{'='*20} BATCH {batch_idx + 1} {'='*20}")

        # 4. Call the function with the current batch
        effectors = model._create_training_effectors(real_batch)

        # 5. Print and inspect the results for ALL samples in the current batch
        num_effectors = effectors['ids'].shape[1]
        current_batch_size = effectors['ids'].shape[0]

        print(f"Total effectors created in this batch: {num_effectors}")
        print(f"Number of samples in this batch: {current_batch_size}")

        for i in range(current_batch_size):
            print(f"\n--- Analysis of Sample {i + 1} / {current_batch_size} (in Batch {batch_idx + 1}) ---")

            sample_types = effectors['types'][i]
            pos_count = (sample_types == 0).sum().item()
            rot_count = (sample_types == 1).sum().item()
            look_count = (sample_types == 2).sum().item()

            print(f"Type Distribution -> Positional: {pos_count}, Rotational: {rot_count}, Look-at: {look_count}")
            print(f"Its IDs:   {effectors['ids'][i]}")
            print(f"Its Types: {effectors['types'][i]}")

    print(f"\n{'='*50}\nInspection complete.")


if __name__ == "__main__":
    inspect_multiple_batches()

# python -m tests.test_create_training_effectors
