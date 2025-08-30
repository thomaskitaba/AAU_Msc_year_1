import itertools
from collections import defaultdict

# Define the graph structure (based on our designed graph)
graph = {
    'nodes': [
        {'id': 0,  'name': 'IsSummer',        'parents': []},
        {'id': 1,  'name': 'HasFlu',          'parents': []},
        {'id': 2,  'name': 'HasFoodPoisoning','parents': []},
        {'id': 3,  'name': 'HasHayFever',     'parents': [0]},  # Parent: IsSummer
        {'id': 4,  'name': 'HasPneumonia',    'parents': []},
        {'id': 5,  'name': 'HasRespiratoryProblems', 'parents': [1, 4, 3]},  # Parents: HasFlu, HasPneumonia, HasHayFever
        {'id': 6,  'name': 'HasGastricProblems',     'parents': [2]},  # Parent: HasFoodPoisoning
        {'id': 7,  'name': 'HasRash',         'parents': [3]},  # Parent: HasHayFever
        {'id': 8,  'name': 'Coughs',          'parents': [5]},  # Parent: HasRespiratoryProblems
        {'id': 9,  'name': 'IsFatigued',      'parents': [1, 4, 3]},  # Parents: HasFlu, HasPneumonia, HasHayFever
        {'id': 10, 'name': 'Vomits',          'parents': [6]},  # Parent: HasGastricProblems
        {'id': 11, 'name': 'HasFever',        'parents': [5]},  # Parent: HasRespiratoryProblems
    ]
}

def integer_to_assignment(n):
    """Convert integer to list of 12 binary values (LSB at index 0)"""
    bin_str = format(n, '012b')
    reversed_bin_str = bin_str[::-1]
    return [int(bit) for bit in reversed_bin_str]

def read_dataset(filename):
    """Read the dataset from file and return as list of integers"""
    dataset = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line:  # Skip empty lines
                try:
                    dataset.append(int(line))
                except ValueError:
                    print(f"Warning: Could not convert '{line}' to integer")
    return dataset

def learn_parameters(dataset, graph):
    """Learn CPT parameters from dataset using counting with Laplace smoothing"""
    
    # Initialize counters for all nodes
    counters = {}
    for node in graph['nodes']:
        node_id = node['id']
        parent_ids = node['parents']
        
        # Initialize counters for all parent configurations
        num_parent_states = 2 ** len(parent_ids)
        counters[node_id] = {
            'true_counts': [0] * num_parent_states,
            'total_counts': [0] * num_parent_states,
            'parent_ids': parent_ids
        }
    
    # Process each data point
    for n in dataset:
        assignment = integer_to_assignment(n)
        
        for node in graph['nodes']:
            node_id = node['id']
            parent_ids = node['parents']
            counter = counters[node_id]
            
            # Get parent configuration index
            parent_config = 0
            for i, parent_id in enumerate(parent_ids):
                parent_value = assignment[parent_id]
                parent_config += parent_value * (2 ** i)
            
            # Get node value
            node_value = assignment[node_id]
            
            # Update counters
            counter['total_counts'][parent_config] += 1
            if node_value == 1:
                counter['true_counts'][parent_config] += 1
    
    # Calculate probabilities with Laplace smoothing
    cpts = {}
    for node_id, counter in counters.items():
        parent_ids = counter['parent_ids']
        num_parent_states = len(counter['true_counts'])
        
        cpt = {}
        for config in range(num_parent_states):
            true_count = counter['true_counts'][config]
            total_count = counter['total_counts'][config]
            
            # Laplace smoothing: P(true) = (count_true + 1) / (total + 2)
            prob_true = (true_count + 1) / (total_count + 2)
            cpt[config] = prob_true
        
        cpts[node_id] = {
            'probabilities': cpt,
            'parent_ids': parent_ids
        }
    
    return cpts

def print_cpt_summary(cpts, graph):
    """Print a summary of the learned CPTs"""
    for node in graph['nodes']:
        node_id = node['id']
        node_name = node['name']
        parent_ids = node['parents']
        parent_names = [graph['nodes'][p]['name'] for p in parent_ids]
        
        print(f"\n=== {node_name} (ID: {node_id}) ===")
        if parent_ids:
            print(f"Parents: {', '.join(parent_names)}")
        else:
            print("Root node (no parents)")
        
        cpt = cpts[node_id]['probabilities']
        for config, prob in cpt.items():
            if parent_ids:
                # Convert config number to binary representation of parent states
                config_bin = format(config, f'0{len(parent_ids)}b')
                config_desc = ", ".join([f"{parent_names[i]}={bool(int(bit))}" 
                                       for i, bit in enumerate(config_bin)])
                print(f"  P({node_name}=true | {config_desc}) = {prob:.4f}")
            else:
                print(f"  P({node_name}=true) = {prob:.4f}")

def save_cpts_to_file(cpts, graph, filename="learned_cpts.txt"):
    """Save the learned CPTs to a file for later use"""
    with open(filename, 'w') as f:
        for node in graph['nodes']:
            node_id = node['id']
            node_name = node['name']
            parent_ids = node['parents']
            parent_names = [graph['nodes'][p]['name'] for p in parent_ids]
            
            f.write(f"\n=== {node_name} (ID: {node_id}) ===\n")
            if parent_ids:
                f.write(f"Parents: {', '.join(parent_names)}\n")
            else:
                f.write("Root node (no parents)\n")
            
            cpt = cpts[node_id]['probabilities']
            for config, prob in cpt.items():
                if parent_ids:
                    config_bin = format(config, f'0{len(parent_ids)}b')
                    config_desc = ", ".join([f"{parent_names[i]}={bool(int(bit))}" 
                                           for i, bit in enumerate(config_bin)])
                    f.write(f"  P({node_name}=true | {config_desc}) = {prob:.6f}\n")
                else:
                    f.write(f"  P({node_name}=true) = {prob:.6f}\n")

# Main execution
if __name__ == "__main__":
    # Read the dataset from file
    print("Reading dataset from dataset.dat...")
    dataset = read_dataset("dataset.dat")
    
    print(f"Loaded {len(dataset)} data points")
    
    # Learn parameters from the dataset
    print("Learning parameters...")
    cpts = learn_parameters(dataset, graph)
    
    # Print the learned CPTs
    print("\nLearned Conditional Probability Tables (with Laplace smoothing):")
    print_cpt_summary(cpts, graph)
    
    # Save CPTs to file for later use
    save_cpts_to_file(cpts, graph, "learned_cpts.txt")
    print(f"\nCPTs saved to 'learned_cpts.txt'")
    
    # Show some statistics
    print(f"\n=== Dataset Statistics ===")
    print(f"Number of data points: {len(dataset)}")
    print(f"Most common values in dataset:")
    
    for i in range(12):
        count_true = sum(1 for n in dataset if integer_to_assignment(n)[i] == 1)
        perc = count_true / len(dataset) * 100
        node_name = graph['nodes'][i]['name']
        print(f"  {node_name}: {count_true}/{len(dataset)} ({perc:.1f}% true)")
        
