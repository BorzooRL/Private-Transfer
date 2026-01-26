import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi, voronoi_plot_2d
from scipy.optimize import minimize
import scipy.io as sio
import pickle, os, argparse, time, random


global_ind = 1
global_obj = 0
stp = .01
M = None
epsilon = None
Load = None

'''Save / Load'''
def load_pickle(filename, max_retries=100, delay_range=(1, 5)):
    """Load a pickle file with retries on IOError."""
    for attempt in range(max_retries):
        try:
            with open(filename, 'rb') as f:
                return pickle.load(f)
        except (IOError, EOFError) as e:
            if attempt < max_retries - 1:
                time.sleep(random.uniform(*delay_range))  # Random delay
            else:
                raise  # Re-raise exception if max retries exceeded

def save_pickle(data, filename, max_retries=100, delay_range=(1, 5)):
    """Save a pickle file with retries on IOError."""
    for attempt in range(max_retries):
        try:
            with open(filename, 'wb') as f:
                pickle.dump(data, f)
            break  # Exit loop if file write was successful
        except IOError as e:
            if attempt < max_retries - 1:
                time.sleep(random.uniform(*delay_range))  # Random delay
            else:
                raise  # Re-raise exception if max retries exceeded
                
def check_voronoi_region(z, constellation_points):
    constellation_points = np.array(constellation_points)
    z = np.array(z)
    distances = np.abs(z[..., np.newaxis] - constellation_points)  # Expanding dimensions for broadcasting
    closest_indices = np.argmin(distances, axis=2)  
    Dict = {}
    for i in range(constellation_points.shape[0]):
        Dict[i] = z[closest_indices == i]
    return Dict


def transition_probabilities(constellation_points):
    p = np.zeros((M, M))
    x_min, x_max = np.min(constellation_points.real) - 5, np.max(constellation_points.real) + 5
    y_min, y_max = np.min(constellation_points.imag) - 5, np.max(constellation_points.imag) + 5
    
    pdf = lambda z, r: np.exp(-np.abs(z - constellation_points[r])**2 / 2) / (2 * np.pi)
    
    x = np.arange(x_min,x_max,stp)
    y = np.arange(y_min,y_max,stp)
    xx, yy = np.meshgrid(x, y)
    regions = check_voronoi_region(xx+1j*yy, constellation_points)
    p = np.zeros((M, M))
    for r in range(M):
        for q in range(M):
            p[r,q] = sum(pdf(regions[q], r) * (stp)**2) # prab of receiving q when r was sent
    
    return p
    

# Step 1: Initialize Constellation Points
def initialize_constellation():
    # theta = np.linspace(0, 2 * np.pi, M, endpoint=False)
    if Load:
        init_pos_flat = load_pickle(f'constellation_M{M}.pckl')
    else: 
        theta = np.sort(np.random.uniform(low=0, high=2*np.pi, size=M))
        Initial = np.random.rand(M)*np.exp(1j * theta)
        init_pos_flat = 0.1 * np.concatenate([np.real(Initial), np.imag(Initial)]) 
    return init_pos_flat


# Step 4: Objective Function
def objective_function(constellation_points_flat):
    real_parts = constellation_points_flat[:M]
    imag_parts = constellation_points_flat[M:]
    constellation_points = real_parts + 1j * imag_parts
    p = transition_probabilities(constellation_points)
    return -np.min(np.diag(p))


# Constraint Function
def constraints(constellation_points_flat):
    real_parts = constellation_points_flat[:M]
    imag_parts = constellation_points_flat[M:]
    constellation_points = real_parts + 1j * imag_parts
    
    p = transition_probabilities(constellation_points)
    
    c = []
    for r in range(M-1):
        for q in range(M):
            c.append(np.exp(epsilon) * p[r, q] - p[r+1, q])
            c.append(p[r+1, q] - np.exp(-epsilon) * p[r, q])
    
    return np.array(c)


def modify_variables(xk):
    global global_obj, global_ind
    global_ind += 1
    
    t1 = objective_function(xk)
    cons = constraints(xk)
    if -t1 > global_obj and sum(cons > 0) == len(cons):
        if os.path.exists(f'constellation_M{M}.pckl'):
            saved_xk = load_pickle(f'constellation_M{M}.pckl')
            saved_ojective = -objective_function(saved_xk)
            if -t1 > saved_ojective:
                save_pickle(xk, f'constellation_M{M}.pckl')
                global_obj = -t1
                print(f'saved. average power: {np.round(np.mean(np.abs(xk)**2),2)}, M: {M}, p_min: {-t1}')
        else:
            save_pickle(xk, f'constellation_M{M}.pckl')
            global_obj = -t1
            print(f'saved. average power: {np.round(np.mean(np.abs(xk)**2),2)}, M: {M}, p_min: {-t1}')

    # print(f'p_min: {-t1}')
    modify_variables.prev_obj = t1


# Main Optimization Function
def optimize_positions():
    while True:
        ITER = 0
        init_pos_flat = initialize_constellation()
        modify_variables.prev_obj = float('inf')
        
        while ITER < 20:
            
            global global_obj 
            if os.path.exists(f'constellation_M{M}.pckl'):
                best_xk = load_pickle(f'constellation_M{M}.pckl')
                global_obj = -objective_function(best_xk)
            else:
                global_obj = 0
            print(f'The best objective so far for {M} is: {global_obj}')
            
            # Define the constraint in the format required by scipy.optimize
            cons = {'type': 'ineq', 'fun': lambda x: constraints(x)}
            result = minimize(lambda x: objective_function(x), init_pos_flat, method='COBYLA', callback=modify_variables, options={'maxiter': 500000, 'tol': 1e-15, 'disp': False, 'rhobeg': 1}, constraints=cons)
            
            ITER += 1
            init_pos_flat = result.x.copy()
            modify_variables.prev_obj = float('inf')
            
            optimal_positions_flat = result.x
            real_parts = optimal_positions_flat[:M]
            imag_parts = optimal_positions_flat[M:]
            optimal_positions = real_parts + 1j * imag_parts
            optimal_P = transition_probabilities(optimal_positions)
            
    return optimal_positions, optimal_P
            

def min_min_distance_indices(vec):
    complex_vec = vec[:M] + 1j * vec[M:]

    # Compute the pairwise distance matrix using broadcasting
    distances = np.abs(complex_vec[:, None] - complex_vec[None, :])

    # Set the diagonal to infinity (so points don't compare to themselves)
    np.fill_diagonal(distances, np.inf)

    # Find the minimum distance for each point
    min_distances = np.min(distances, axis=1)

    # Find the index of the point with the maximum of the minimum distances
    min_min_index = np.argmin(min_distances)

    # Return the indices in the original `vec` for the real and imaginary parts
    real_index = min_min_index
    imag_index = min_min_index + M

    return real_index, imag_index, min(min_distances)


def main(M1, epsilon1, Load1):
    global M, epsilon, Load
    M = M1
    Load = Load1 == 1
    epsilon = epsilon1
    optimal_positions, optimal_P = optimize_positions()
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process some variables.')
    parser.add_argument('--M1', type = int, help = 'number of messages', default = 3)
    parser.add_argument('--epsilon1', type = float, help = 'epsilon', default = 1.)
    parser.add_argument('--Load1', type = int, help = 'Load', default = 0)
    args = parser.parse_args()
    
    args = parser.parse_args()
    main(args.M1, args.epsilon1, args.Load1)