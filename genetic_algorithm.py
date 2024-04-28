## Importing Libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import comb
from scipy.fft import fft, fftfreq, ifft
from datetime import datetime
import random
import pickle


# Function to calculate the sum of squared differences between sine function and Bezier curve (For calculating Control Points)
def objective(params, x, y_sine):
    # Unpack the parameters
    p0_x, p1_x, p1_y, p2_x, p2_y, p3_x, p3_y, p4_x, p4_y, \
    p5_x, p5_y, p6_x, p6_y, p7_x, p7_y, p8_x = params
    
    # Bezier curve equation
    bezier_y = (
    (1 - x)**8 * y_sine[0] + 
    8 * (1 - x)**7 * x * p1_y +
    28 * (1 - x)**6 * x**2 * p2_y +
    56 * (1 - x)**5 * x**3 * p3_y + 
    70 * (1 - x)**4 * x**4 * p4_y +
    56 * (1 - x)**3 * x**5 * p5_y + 
    28 * (1 - x)**2 * x**6 * p6_y +
    8 * (1 - x) * x**7 * p7_y +
    x**8 * y_sine[999]
)
    
    # Calculate the sum of squared differences
    return np.sum((bezier_y - y_sine)**2)

# Function to generate a sine function as the target
def generate_sine_curve(x, frequency, amplitude, phase):
    return amplitude * np.sin(2 * np.pi * frequency * x + phase)

# Function to calculate the Bezier curve
def bezier_curve(t, control_points):
    n = len(control_points) - 1
    result = 0
    for i in range(n + 1):
        result += control_points[i] * comb(n, i) * (1 - t)**(n - i) * t**i
    return result

# Function to convert floating point numbers to 8 bit binary
def float_to_binary8(value):
    # Handle special cases
    if value == 0.0:
        return '00000000'
    if value == -0.0:
        return '10000000'

    # Handle negative numbers
    if value < 0:
        value = -value
        sign = '1'
    else:
        sign = '0'

    # Convert the integer part
    integer_part = int(value)
    integer_binary = bin(integer_part)[2:].zfill(4)

    # Convert the fractional part
    fractional_part = value - integer_part
    fractional_binary = ''
    for _ in range(3):
        fractional_part *= 2
        if fractional_part >= 1:
            fractional_binary += '1'
            fractional_part -= 1
        else:
            fractional_binary += '0'

    # Combine the sign, integer, and fractional parts
    return sign + integer_binary + fractional_binary

# Function to convert 8 bit binary to floating point numbers
def binary8_to_float(binary_str):
    # Handle special cases
    if binary_str == '00000000':
        return 0.0
    if binary_str == '10000000':
        return -0.0

    # Extract the sign
    sign = binary_str[0]

    # Extract the integer part
    integer_binary = binary_str[1:5]
    integer_part = int(integer_binary, 2)

    # Extract the fractional part
    fractional_binary = binary_str[5:]
    fractional_part = 0.0
    for i, bit in enumerate(fractional_binary):
        if bit == '1':
            fractional_part += 1 / (2 ** (i + 1))

    # Combine the sign, integer, and fractional parts
    value = integer_part + fractional_part
    if sign == '1':
        value = -value

    return value

def initialize_population(arrays):
    population = []
    for array in arrays:
        individual = []
        for chromosome_data in array:
            chromosome = ''.join(str(bit) for bit in chromosome_data)
            individual.append(chromosome)
        population.append(individual)
    return population

# Function to calculate the fitness of an individual
def calculate_fitness(individual_binary):
    # convert binary y coordinate to floating point
    individual = np.empty(individual_binary.shape, dtype='U8')
    for i, value in np.ndenumerate(individual_binary):
        individual[i] = binary8_to_float(value)

    # bezier curve from control points
    t_values = np.linspace(0, 1, 1000)
    bezier_curve_y = [bezier_curve(t, individual) for t in t_values]

    ## Constructing the best fit sine curve
    fft_result = fft(bezier_curve_y)
    freqs = fftfreq(1000, d=1/1000)
    dominant_freq_index = np.argmax(np.abs(fft_result))
    new_pitching_freq = freqs[dominant_freq_index]
    # Construct sine curve with dominant frequency
    t = np.arange(len(bezier_curve_y))
    sine_curve_dominant = np.sin(2 * np.pi * new_pitching_freq * t)
    # Calculate amplitude ratio
    new_pitching_amplitude = np.max(bezier_curve_y) / np.max(sine_curve_dominant)
    if new_pitching_amplitude > np.radians(15):
        new_pitching_amplitude = np.radians(15)
    x_sine = np.linspace(0, 1, 1000)
    new_pitching_y_sine = generate_sine_curve(x_sine, new_pitching_freq, new_pitching_amplitude, np.pi/2)
    new_heaving_freq = new_pitching_freq
    new_heaving_y_sine = generate_sine_curve(x_sine, new_heaving_freq, 0.03, 0)

    '''Code for connecting fitness function with the simulation'''
    return ## result

## Functions to perform crossover between two parents and mutation

# Single Point Crossover
def single_point_crossover(chromosome1, chromosome2):
    crossover_point = np.random.randint(1, len(chromosome1))
    offspring1 = chromosome1[:crossover_point] + chromosome2[crossover_point:]
    offspring2 = chromosome2[:crossover_point] + chromosome1[crossover_point:]
    return offspring1, offspring2

# Two Point Crossover
def two_point_crossover(chromosome1, chromosome2):
    point1 = np.random.randint(1, len(chromosome1))
    point2 = np.random.randint(point1, len(chromosome1))
    offspring1 = chromosome1[:point1] + chromosome2[point1:point2] + chromosome1[point2:]
    offspring2 = chromosome2[:point1] + chromosome1[point1:point2] + chromosome2[point2:]
    return offspring1, offspring2

# Uniform Crossover
def uniform_crossover(chromosome1, chromosome2):
    offspring1 = []
    offspring2 = []
    for bit1, bit2 in zip(chromosome1, chromosome2):
        if np.random.rand() < 0.5:
            offspring1.append(bit1)
            offspring2.append(bit2)
        else:
            offspring1.append(bit2)
            offspring2.append(bit1)
    return ''.join(offspring1), ''.join(offspring2)

# Mutation
def mutation(chromosome, mutation_rate):
    mutated_chromosome = ''
    for bit in chromosome:
        if np.random.rand() < mutation_rate:
            mutated_chromosome += '1' if bit == '0' else '0'
        else:
            mutated_chromosome += bit
    return mutated_chromosome

# Main genetic algorithm loop
def genetic_algorithm(pitching_arrays):
    population = initialize_population(pitching_arrays)
    crossover_method = np.random.choice([single_point_crossover, two_point_crossover, uniform_crossover])

    for generation in range(100): # number of generations 100
        best_parent_score = best_offspring_score
        best_parent = best_offspring
        # Calculate fitness for each individual in the population
        fitness_map = {individual: calculate_fitness(individual) for individual in population} # heaving_arrays fixed
        fitness_scores = [fitness_map[individual] for individual in population]
        best_offspring_score = max(fitness_scores)
        for individual, fitness_score in fitness_map.items():
            if fitness_score == best_offspring_score:
                best_offspring = individual

        # Select individuals based on fitness
        assumed_fitness_score = 0.6 
        '''get this checked'''
        # Sort the population based on fitness scores in descending order
        sorted_population = sorted(population, key=lambda x: fitness_map[x], reverse=True)
        # Select the top three individuals
        selected_individuals = sorted_population[:3]
        # Create a fitness map for selected individuals
        selected_fitness_map = {individual: fitness_map[individual] for individual in selected_individuals}
        # Save selected fitness map to a file
        with open('selected_fitness_map_gen_{:03d}.pkl'.format(generation+1), 'wb') as f:
            pickle.dump(selected_fitness_map, f)

        # Check if the first individual in the sorted population meets the criteria
        if fitness_map[sorted_population[0]] >= 0.9 * assumed_fitness_score:
            best_individual = sorted_population[0]
        else:
            # If no suitable individual is found, select the one with the highest fitness score
            best_individual = sorted_population[0]

        # Return the best_individual
        return best_individual

        # Perform crossover and mutation to generate offspring
        offsprings = []
        num_offspring = 8
        mutation_rate = 0.1

        # Choose a crossover method
        if best_parent_score >= best_offspring_score:
            if crossover_method == single_point_crossover:
                crossover_method == two_point_crossover
            elif crossover_method == two_point_crossover:
                crossover_method == uniform_crossover
            else:
                crossover_method == single_point_crossover

        for i in range(len(selected_individuals[0])):
            child1, child2 = crossover_method(selected_individuals[0][i], selected_individuals[1][i])
            #offsprings.append(child1)
            #offsprings.append(child2)
            
            # Perform mutation on each offspring
            mutated_child1 = mutation(child1, mutation_rate)
            mutated_child2 = mutation(child2, mutation_rate)
            #offsprings.append(mutated_child1)
            #offsprings.append(mutated_child2)

            for individual in [mutated_child1, mutated_child2]:
                # convert binary y coordinate to floating point
                individual_float = np.empty(individual.shape, dtype='U8')
                for i, value in np.ndenumerate(individual):
                    individual_float[i] = binary8_to_float(value)

                # bezier curve from control points
                t_values = np.linspace(0, 1, 1000)
                bezier_curve_y = [bezier_curve(t, individual_float) for t in t_values]

                ## Constructing the best fit sine curve
                fft_result = fft(bezier_curve_y)
                freqs = fftfreq(1000, d=1/1000)
                dominant_freq_index = np.argmax(np.abs(fft_result))
                new_pitching_freq = freqs[dominant_freq_index]
                # Construct sine curve with dominant frequency
                t = np.arange(len(bezier_curve_y))
                sine_curve_dominant = np.sin(2 * np.pi * new_pitching_freq * t)
                # Calculate amplitude ratio
                new_pitching_amplitude = np.max(bezier_curve_y) / np.max(sine_curve_dominant)
                if new_pitching_amplitude > np.radians(15):
                    new_pitching_amplitude = np.radians(15)
                if new_pitching_amplitude < np.radians(5):
                    new_pitching_amplitude = np.radians(5)
                x_sine = np.linspace(0, 1, 1000)
                new_pitching_y_sine = generate_sine_curve(x_sine, new_pitching_freq, new_pitching_amplitude, np.pi/2)
                new_heaving_freq = new_pitching_freq
                new_heaving_y_sine = generate_sine_curve(x_sine, new_heaving_freq, 0.03, 0)

                # Bezier Control Points from curve
                initial_guess_params = [0, 0.125, 0, 0.25, 0, 0.375, -1, 0.5, -1, 0.625, 0, 0.75, 0, 0.875, 1, 1] # p0_y and p8_y not considered

                # Optimize control points to minimize the difference between sine function and Bezier curve
                heaving_result = minimize(objective, initial_guess_params, args=(x_sine, new_heaving_y_sine), method='L-BFGS-B')
                pitching_result = minimize(objective, initial_guess_params, args=(x_sine, new_pitching_y_sine), method='L-BFGS-B')

                # Extract optimized control points
                heaving_optimized_params = heaving_result.x
                h_p0_x, h_p1_x, h_p1_y, h_p2_x, h_p2_y, h_p3_x, h_p3_y, h_p4_x, h_p4_y, h_p5_x, h_p5_y, h_p6_x, h_p6_y, h_p7_x, h_p7_y, h_p8_x = heaving_optimized_params
                h_p0_y = new_heaving_y_sine[0]
                h_p8_y = new_heaving_y_sine[999]

                heaving_control_points = [h_p0_x, h_p0_y, h_p1_x, h_p1_y, h_p2_x, h_p2_y, h_p3_x, h_p3_y, h_p4_x, h_p4_y, h_p5_x, h_p5_y, h_p6_x, h_p6_y, h_p7_x, h_p7_y, h_p8_x, h_p8_y]

                pitching_optimized_params = pitching_result.x
                p_p0_x, p_p1_x, p_p1_y, p_p2_x, p_p2_y, p_p3_x, p_p3_y, p_p4_x, p_p4_y, p_p5_x, p_p5_y, p_p6_x, p_p6_y, p_p7_x, p_p7_y, p_p8_x = pitching_optimized_params
                p_p0_y = new_pitching_y_sine[0]
                p_p8_y = new_pitching_y_sine[999]

                pitching_control_points = [p_p0_x, p_p0_y, p_p1_x, p_p1_y, p_p2_x, p_p2_y, p_p3_x, p_p3_y, p_p4_x, p_p4_y, p_p5_x, p_p5_y, p_p6_x, p_p6_y, p_p7_x, p_p7_y, p_p8_x, p_p8_y]

                ## Control Points to Binary
                heaving_control_points_x = np.array(heaving_control_points[::2])
                heaving_control_points_y = np.array(heaving_control_points[1::2])

                heaving_control_points_y_binary = np.empty(heaving_control_points_y.shape, dtype='U8')

                for i, value in np.ndenumerate(heaving_control_points_y):
                    heaving_control_points_y_binary[i] = float_to_binary8(value)

                pitching_control_points_x = np.array(pitching_control_points[::2])
                pitching_control_points_y = np.array(pitching_control_points[1::2])

                pitching_control_points_y_binary = np.empty(pitching_control_points_y.shape, dtype='U8')

                for i, value in np.ndenumerate(pitching_control_points_y):
                    pitching_control_points_y_binary[i] = float_to_binary8(value) 

                offsprings.append(pitching_control_points_y_binary)

        # Replace the old population with the new population (parents + offspring)
        if len(offsprings) >= 8:
            population = offsprings[:8]
        if len(offsprings) < 8:
            population = offsprings + selected_individuals
            population = population[:8]

    # Return the best individual from the final population
    best_individual = max(population, key=calculate_fitness)
    return best_individual


def main():
    
    # Define arrays with heaving and pitching frequencies and amplitudes
    heaving_arrays = [None] * 10
    pitching_arrays = [None] * 10

    for j in range(8): # Population size 8
        # Strouhal number range taken: 0.1 to 0.8
        St_range = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8]
        multiplier = 12.5/6.0
        freq_range = [element * multiplier for element in St_range]
        pitching_amplitude_range = (np.radians(5), np.radians(15)) 
        '''get this checked'''

        # Set the frequency, amplitude, and phase of the sine curve as needed
        heaving_frequency = freq_range[j]
        heaving_amplitude = 0.03
        #heaving_phase = 0

        pitching_frequency = heaving_frequency
        pitching_amplitude = np.random.uniform(*pitching_amplitude_range)
        #pitching_phase = np.pi/2

        x_sine = np.linspace(0, 1, 1000)
        heaving_y_sine = generate_sine_curve(x_sine, heaving_frequency, heaving_amplitude, 0)
        pitching_y_sine = generate_sine_curve(x_sine, pitching_frequency, pitching_amplitude, np.pi/2)

        # Bezier Control Points from curve
        initial_guess_params = [0, 0.125, 0, 0.25, 0, 0.375, -1, 0.5, -1, 0.625, 0, 0.75, 0, 0.875, 1, 1] # p0_y and p8_y not considered

        # Optimize control points to minimize the difference between sine function and Bezier curve
        heaving_result = minimize(objective, initial_guess_params, args=(x_sine, heaving_y_sine), method='L-BFGS-B')
        pitching_result = minimize(objective, initial_guess_params, args=(x_sine, pitching_y_sine), method='L-BFGS-B')

        # Extract optimized control points
        heaving_optimized_params = heaving_result.x
        h_p0_x, h_p1_x, h_p1_y, h_p2_x, h_p2_y, h_p3_x, h_p3_y, h_p4_x, h_p4_y, h_p5_x, h_p5_y, h_p6_x, h_p6_y, h_p7_x, h_p7_y, h_p8_x = heaving_optimized_params
        h_p0_y = heaving_y_sine[0]
        h_p8_y = heaving_y_sine[999]

        heaving_control_points = [h_p0_x, h_p0_y, h_p1_x, h_p1_y, h_p2_x, h_p2_y, h_p3_x, h_p3_y, h_p4_x, h_p4_y, h_p5_x, h_p5_y, h_p6_x, h_p6_y, h_p7_x, h_p7_y, h_p8_x, h_p8_y]

        pitching_optimized_params = pitching_result.x
        p_p0_x, p_p1_x, p_p1_y, p_p2_x, p_p2_y, p_p3_x, p_p3_y, p_p4_x, p_p4_y, p_p5_x, p_p5_y, p_p6_x, p_p6_y, p_p7_x, p_p7_y, p_p8_x = pitching_optimized_params
        p_p0_y = pitching_y_sine[0]
        p_p8_y = pitching_y_sine[999]

        pitching_control_points = [p_p0_x, p_p0_y, p_p1_x, p_p1_y, p_p2_x, p_p2_y, p_p3_x, p_p3_y, p_p4_x, p_p4_y, p_p5_x, p_p5_y, p_p6_x, p_p6_y, p_p7_x, p_p7_y, p_p8_x, p_p8_y]

        ## Control Points to Binary
        heaving_control_points_x = np.array(heaving_control_points[::2])
        heaving_control_points_y = np.array(heaving_control_points[1::2])

        heaving_control_points_y_binary = np.empty(heaving_control_points_y.shape, dtype='U8')

        for i, value in np.ndenumerate(heaving_control_points_y):
            heaving_control_points_y_binary[i] = float_to_binary8(value)

        pitching_control_points_x = np.array(pitching_control_points[::2])
        pitching_control_points_y = np.array(pitching_control_points[1::2])

        pitching_control_points_y_binary = np.empty(pitching_control_points_y.shape, dtype='U8')

        for i, value in np.ndenumerate(pitching_control_points_y):
            pitching_control_points_y_binary[i] = float_to_binary8(value) 

        heaving_arrays[j] = heaving_control_points_y_binary
        pitching_arrays[j] = pitching_control_points_y_binary

    best_solution = genetic_algorithm(pitching_arrays)
    print("Best solution:", best_solution)
    print("Fitness:", calculate_fitness(best_solution))
    
if __name__ == "__main__":
    main()
