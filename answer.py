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
        {'id': 10, 'name': 'Vomits',          'parents': [6, 4]},  # Parent: HasGastricProblems
        {'id': 11, 'name': 'HasFever',        'parents': [5, 4]},  # Parent: HasRespiratoryProblems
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

def query_model(evidence_dict, query_vars, cpts, graph, use_true_joint=False, true_joint=None):
    """
    Answer a probabilistic query using either the learned model or true joint distribution
    """
    if use_true_joint and true_joint is None:
        raise ValueError("true_joint must be provided when use_true_joint=True")
    
    # Convert variable names to indices
    evidence_indices = {}
    for var_name, value in evidence_dict.items():
        var_idx = next((node['id'] for node in graph['nodes'] if node['name'] == var_name), None)
        if var_idx is not None:
            evidence_indices[var_idx] = value
    
    query_indices = []
    for var_name in query_vars:
        var_idx = next((node['id'] for node in graph['nodes'] if node['name'] == var_name), None)
        if var_idx is not None:
            query_indices.append(var_idx)
    
    if use_true_joint:
        return query_true_joint(evidence_indices, query_indices, true_joint, graph)
    else:
        return query_bayesian_network(evidence_indices, query_indices, cpts, graph)

def query_bayesian_network(evidence_indices, query_indices, cpts, graph):
    """
    Query the Bayesian network using exhaustive enumeration
    """
    # Initialize results
    results = {var_idx: {0: 0.0, 1: 0.0} for var_idx in query_indices}
    total_prob = 0.0
    
    # Enumerate all possible assignments
    for assignment_int in range(4096):
        assignment = integer_to_assignment(assignment_int)
        
        # Check if assignment is consistent with evidence
        consistent = True
        for var_idx, value in evidence_indices.items():
            if assignment[var_idx] != value:
                consistent = False
                break
        
        if consistent:
            # Calculate probability of this assignment using our model
            prob = calculate_model_probability(assignment_int, cpts, graph)
            
            # Add to results for query variables
            for var_idx in query_indices:
                results[var_idx][assignment[var_idx]] += prob
            
            total_prob += prob
    
    # Normalize results
    if total_prob > 0:
        for var_idx in query_indices:
            results[var_idx][0] /= total_prob
            results[var_idx][1] /= total_prob
    
    return results

def query_true_joint(evidence_indices, query_indices, true_joint, graph):
    """
    Query the true joint distribution
    """
    results = {var_idx: {0: 0.0, 1: 0.0} for var_idx in query_indices}
    total_prob = 0.0
    
    for assignment_int in range(4096):
        assignment = integer_to_assignment(assignment_int)
        
        # Check if assignment is consistent with evidence
        consistent = True
        for var_idx, value in evidence_indices.items():
            if assignment[var_idx] != value:
                consistent = False
                break
        
        if consistent:
            prob = true_joint[assignment_int]
            
            # Add to results for query variables
            for var_idx in query_indices:
                results[var_idx][assignment[var_idx]] += prob
            
            total_prob += prob
    
    # Normalize results
    if total_prob > 0:
        for var_idx in query_indices:
            results[var_idx][0] /= total_prob
            results[var_idx][1] /= total_prob
    
    return results

def print_query_results(results, graph, query_name):
    """
    Print query results in a readable format
    """
    print(f"\n=== {query_name} ===")
    
    for var_idx, dist in results.items():
        var_name = next((node['name'] for node in graph['nodes'] if node['id'] == var_idx), f"Var{var_idx}")
        print(f"P({var_name}=true) = {dist[1]:.6f}")
        print(f"P({var_name}=false) = {dist[0]:.6f}")

def compare_queries(evidence_dict, query_vars, cpts, graph, true_joint):
    """
    Compare query results between model and true joint distribution
    """
    print(f"\n{'='*60}")
    print(f"QUERY: Given {evidence_dict}, find P({query_vars})")
    print(f"{'='*60}")
    
    # Query using our model
    model_results = query_model(evidence_dict, query_vars, cpts, graph, use_true_joint=False)
    print("\n--- Our Model Results ---")
    print_query_results(model_results, graph, "Bayesian Network Query")
    
    # Query using true joint distribution
    true_results = query_model(evidence_dict, query_vars, cpts, graph, use_true_joint=True, true_joint=true_joint)
    print("\n--- True Distribution Results ---")
    print_query_results(true_results, graph, "True Joint Distribution Query")
    
    # Calculate differences
    print("\n--- Differences ---")
    for var_name in query_vars:
        var_idx = next((node['id'] for node in graph['nodes'] if node['name'] == var_name))
        model_prob = model_results[var_idx][1]
        true_prob = true_results[var_idx][1]
        diff = abs(model_prob - true_prob)
        print(f"P({var_name}=true): Model={model_prob:.6f}, True={true_prob:.6f}, Diff={diff:.6f}")

def run_demonstration_queries(cpts, graph, true_joint):
    """
    Run queries that demonstrate different types of reasoning
    """
    
    # 1. CAUSAL REASONING: Cause -> Effect
    print("\n" + "="*80)
    print("1. CAUSAL REASONING: Cause -> Effect")
    print("Query: P(Coughs | HasFlu=true)")
    compare_queries(
        {'HasFlu': 1}, 
        ['Coughs'], 
        cpts, graph, true_joint
    )
    
    # 2. EVIDENTIAL REASONING: Effect -> Cause  
    print("\n" + "="*80)
    print("2. EVIDENTIAL REASONING: Effect -> Cause")
    print("Query: P(HasFlu | Coughs=true)")
    compare_queries(
        {'Coughs': 1}, 
        ['HasFlu'], 
        cpts, graph, true_joint
    )
    
    # 3. INTER-CAUSAL REASONING (Explaining Away)
    print("\n" + "="*80)
    print("3. INTER-CAUSAL REASONING: Explaining Away")
    print("Query: P(HasFlu | Coughs=true, HasPneumonia=true)")
    compare_queries(
        {'Coughs': 1, 'HasPneumonia': 1}, 
        ['HasFlu'], 
        cpts, graph, true_joint
    )
    
    # 4. Assignment examples
    print("\n" + "="*80)
    print("4. ASSIGNMENT EXAMPLE QUERIES")
    
    # Example 1: Flu given fever and cough
    print("\nExample 1: P(HasFlu | HasFever=true, Coughs=true)")
    compare_queries(
        {'HasFever': 1, 'Coughs': 1}, 
        ['HasFlu'], 
        cpts, graph, true_joint
    )
    
    # Example 2: Symptoms given pneumonia
    print("\nExample 2: P(Symptoms | HasPneumonia=true)")
    compare_queries(
        {'HasPneumonia': 1}, 
        ['HasRash', 'Coughs', 'IsFatigued', 'Vomits', 'HasFever'], 
        cpts, graph, true_joint
    )
    
    # Example 3: Vomiting in summer
    print("\nExample 3: P(Vomits | IsSummer=true)")
    compare_queries(
        {'IsSummer': 1}, 
        ['Vomits'], 
        cpts, graph, true_joint
    )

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
    
    # Step 3: Run demonstration queries
    print("\n" + "="*80)
    print("RUNNING DEMONSTRATION QUERIES")
    print("="*80)
    
    run_demonstration_queries(cpts, graph, true_joint)
    
    print("\nQuery demonstration completed!")