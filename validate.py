import itertools
import math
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

def read_joint_distribution(filename):
    """
    Reads the true joint distribution from joint.dat
    Returns a list where index i is the probability of assignment i
    """
    true_joint = [0.0] * 4096  # 2^12 = 4096 possible assignments
    
    with open(filename, 'r') as f:
        for i, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) >= 2:
                assignment_int = int(parts[0])
                probability = float(parts[1])
                true_joint[assignment_int] = probability
    
    return true_joint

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

def calculate_model_probability(assignment_int, cpts, graph):
    """
    Calculate P(assignment) using our Bayesian network model
    """
    assignment = integer_to_assignment(assignment_int)
    log_prob = 0.0
    
    for node in graph['nodes']:
        node_id = node['id']
        parent_ids = node['parents']
        
        # Get parent configuration
        parent_config = 0
        for i, parent_id in enumerate(parent_ids):
            parent_value = assignment[parent_id]
            parent_config += parent_value * (2 ** i)
        
        # Get the probability from CPT
        prob_true = cpts[node_id]['probabilities'][parent_config]
        
        # If node is true, use prob_true, else use 1 - prob_true
        if assignment[node_id] == 1:
            node_prob = prob_true
        else:
            node_prob = 1 - prob_true
        
        # Add to log probability (we'll convert back later)
        log_prob += math.log(node_prob) if node_prob > 0 else -float('inf')
    
    return math.exp(log_prob)

def calculate_l1_distance(true_joint, model_probs):
    """
    Calculate L1 distance: Σ |P_true(i) - P_model(i)|
    """
    l1_distance = 0.0
    for i in range(4096):
        l1_distance += abs(true_joint[i] - model_probs[i])
    return l1_distance

def calculate_kl_divergence(true_joint, model_probs):
    """
    Calculate KL divergence: Σ P_true(i) * log(P_true(i) / P_model(i))
    """
    kl_divergence = 0.0
    for i in range(4096):
        if true_joint[i] > 0:
            if model_probs[i] > 0:
                kl_divergence += true_joint[i] * math.log(true_joint[i] / model_probs[i])
            else:
                # Avoid division by zero - this would be infinity
                kl_divergence += float('inf')
    return kl_divergence

def calculate_accuracy_metrics(true_joint, cpts, graph):
    """
    Calculate all accuracy metrics by comparing true joint with our model
    """
    print("Calculating model probabilities for all 4096 assignments...")
    
    # Precompute all model probabilities
    model_probs = [0.0] * 4096
    for i in range(4096):
        model_probs[i] = calculate_model_probability(i, cpts, graph)
        if i % 500 == 0:  # Show progress
            print(f"Processed {i}/4096 assignments...")
    
    # Verify both distributions sum to ~1
    true_sum = sum(true_joint)
    model_sum = sum(model_probs)
    print(f"True distribution sum: {true_sum:.6f}")
    print(f"Model distribution sum: {model_sum:.6f}")
    
    # Calculate distances
    l1_dist = calculate_l1_distance(true_joint, model_probs)
    kl_div = calculate_kl_divergence(true_joint, model_probs)
    
    return l1_dist, kl_div, model_probs

# Main execution
if __name__ == "__main__":
    # Step 1: Learn parameters from dataset.dat
    print("Reading dataset from dataset.dat...")
    dataset = read_dataset("dataset.dat")
    print(f"Loaded {len(dataset)} data points")
    
    print("Learning parameters...")
    cpts = learn_parameters(dataset, graph)
    print("Parameter learning completed!")
    
    # Step 2: Read the true joint distribution
    print("Reading true joint distribution from joint.dat...")
    true_joint = read_joint_distribution("joint.dat")
    
    # Step 3: Calculate accuracy metrics
    l1_distance, kl_divergence, model_probs = calculate_accuracy_metrics(true_joint, cpts, graph)
    
    print(f"\n=== Model Accuracy Results ===")
    print(f"L1 Distance: {l1_distance:.6f}")
    print(f"KL Divergence: {kl_divergence:.6f}")
    
    # Save results to file
    with open("accuracy_results.txt", "w") as f:
        f.write("=== Model Accuracy Results ===\n")
        f.write(f"L1 Distance: {l1_distance:.6f}\n")
        f.write(f"KL Divergence: {kl_divergence:.6f}\n")
        f.write(f"Dataset size: {len(dataset)} samples\n")
    
    print("Results saved to accuracy_results.txt")