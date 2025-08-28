import torch

from poser.dataset import BaseDataModule
from poser.model import ProtoResModel


def inspect_network_input():
    """
    Loads several batches of real data and inspects the output of the
    _prepare_network_input function for each one.
    """
    print("--- Running Inspection for _prepare_network_input ---")

    # --- Configuration ---
    num_batches_to_inspect = 5
    batch_size_for_test = 2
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

    train_loader = data_module.train_dataloader()

    # 3. Loop through the dataloader
    print(f"\nWill inspect the next {num_batches_to_inspect} batches...")
    for batch_idx, real_batch in enumerate(train_loader):
        if batch_idx >= num_batches_to_inspect:
            break

        print(f"\n{'='*20} BATCH {batch_idx + 1} {'='*20}")

        # 4. Call the relevant functions
        # We need to create effectors first, as they are the input to our target function
        effectors = model._create_training_effectors(real_batch)
        final_node_features = model._prepare_network_input(effectors)

        # 5. Print and inspect the results
        print(f"Shape of final_node_features tensor: {final_node_features.shape}")

        # Get dimensions from model hyperparameters for splitting the feature vector
        constraint_dim = model.hparams.state_encoder_dim
        id_dim = model.hparams.embedding_dim

        current_batch_size = final_node_features.shape[0]
        for i in range(current_batch_size):
            print(f"\n--- Analysis of Sample {i + 1} / {current_batch_size} (in Batch {batch_idx + 1}) ---")

            sample_effector_ids = effectors['ids'][i].tolist()
            print(f"Effector IDs for this sample: {sample_effector_ids}")

            # Let's inspect a few interesting joints: the first effector and joint 0 (if it's not an effector)
            joints_to_inspect = {sample_effector_ids[0]}  # Use a set to avoid duplicates
            if 0 not in joints_to_inspect:
                joints_to_inspect.add(0)
            if 1 not in joints_to_inspect:
                joints_to_inspect.add(1)

            for joint_id in sorted(list(joints_to_inspect)):
                is_effector = joint_id in sample_effector_ids
                print(f"\n... Inspecting Joint {joint_id} ...")
                print(f"    Is Effector: {'Yes' if is_effector else 'No'}")

                # Get the full feature vector for this joint
                joint_feature_vector = final_node_features[i, joint_id]

                # Split the vector into its two parts
                constraint_part = joint_feature_vector[:constraint_dim]
                id_part = joint_feature_vector[constraint_dim:]

                # Check the magnitude of each part to see if it's zero or non-zero
                constraint_sum = torch.sum(torch.abs(constraint_part)).item()
                id_sum = torch.sum(torch.abs(id_part)).item()

                print(f"    Constraint Features Sum: {constraint_sum:.4f} "
                      f"({'Non-zero' if constraint_sum > 1e-6 else 'ZERO'})")
                print(f"    ID Embedding Sum:        {id_sum:.4f} "
                      f"({'Non-zero' if id_sum > 1e-6 else 'ZERO'})")

    print(f"\n{'='*50}\nInspection complete.")


if __name__ == "__main__":
    inspect_network_input()

# python -m tests.test_prepare_network_input
