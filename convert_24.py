"""
Print out the IEEE 24 bus system from Transmission Lines table 5:
https://backend.orbit.dtu.dk/ws/portalfiles/portal/120568114/An_Updated_Version_of_the_IEEE_RTS_24Bus_System_for_Electricty_Market_an....pdf

"""
import numpy as np
def weight_calculation(reactant_value:float): # capacity?, just use reactant for now
    return 1/reactant_value

def convert_iee_to_matrix(n:int, from_list:list[int], to_list:list[int], reactant:list[float]): # capacity
    assert len(from_list) == len(to_list) == len(reactant), "from_list, to_list, and reactant must have the same length"
    assert n<= len(from_list) or n<= len(to_list), "n should be smaller than the length of from_list and to_list"

    matrix = [[0 for _ in range(n)] for _ in range(n)]

    # update matrix
    for i in range(len(reactant)):
        matrix[from_list[i]-1][to_list[i]-1] = weight_calculation(reactant[i])


    assert np.count_nonzero(matrix) == len(reactant), "Different # of non-zero elements in the matrix and reactant list"

    return matrix 

from_list = [1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 14, 15, 15, 15, 16, 16, 17, 17, 18, 19, 20, 21]
to_list = [2,3,5,4,6,9,24,9,10,10,8,9,10,11,12,11,12,13,14,13,23,23,16,16,21,24,17,19,18,22,21,20,23,22]
reactance = [0.0146, 0.2253, 0.0907, 0.1356, 0.205, 0.1271, 0.084, 0.111, 0.094, 0.0642, 0.0652, 0.1762, 0.1762, 0.084, 0.084, 0.084, 0.084, 0.0488, 0.0426, 0.0488, 0.0985, 0.0884, 0.0594, 0.0172, 0.0249, 0.0529, 0.0263, 0.0234, 0.0143, 0.1069, 0.0132, 0.0203, 0.0112, 0.0692]

print(convert_iee_to_matrix(24, from_list, to_list, reactance))
