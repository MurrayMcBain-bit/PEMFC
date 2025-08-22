import numpy as np
import matplotlib.pyplot as plt


# PEMFC Model Class

class PEMFC:
        def __init__(self, cellArea, membt, numCells, Ilim, XOverI, Rohm, B, Iden, Psi, D, ambT = 298.15, ambP = 101325):
                "Establish required constants and coefficients for the PEMFC model."
                self.ambT = ambT                                                                                # Ambient temperature in Kelvin
                self.ambP = ambP                                                                                # Ambient pressure in Pascals
                self.cellArea = cellArea                                                                        # Area of each cell in square centimeters
                self.membt = membt*100                                                                          # Membrane thickness in centimeters
                self.numCells = numCells                                                                        # Number of cells in the stack
                self.Rohm = Rohm                                                                                # Ohmic resistance in Ohms
                self.Ilim = Ilim                                                                                # Current limit in Amperes
                self.Gibs = -237.17E3                                                                           # Gibbs free energy in Joules per mole
                self.F = 96485                                                                                  # Faraday's constant in Coulombs per mole
                self.R = 8.314                                                                                  # Universal gas constant in J per mole Kelvin
                self.DelS = -164                                                                                # Entropy change in J per mole Kelvin
                self.Psi = Psi                                                                                  # Member hydration coefficent
                self.B = B                                                                                      # Activation loss coefficient
                self.Iden = Iden                                                                                # Cathode Current Density
                self.XOverI = XOverI                                                                            # Open-Circuit Voltage Fuel Crossover Current
                self.D = D

        def NerstVoltage(self, P_O2, P_H2, P_H2O, T):
                "Calculate the Nerst voltage of the PEMFC."
                """@article{saeed2015modeling,
                title={Modeling and analysis of renewable PEM fuel cell system},
                author={Saeed, Eng Waseem and Warkozek, Eng Ghaith},
                journal={Energy Procedia},
                volume={74},
                pages={87--101},
                year={2015},
                publisher={Elsevier}
                }"""
                E0 = -(self.Gibs / (2*self.F)) 
                ES = (self.DelS/(2*self.F))*(T-self.ambT)
                EP = ((self.R*T)/(2*self.F))*np.log((np.sqrt(P_O2)*P_H2)/(P_H2O))
                E = E0 + ES + EP
                return E
        def SpecRMemb(self, I, T):
                "Calculate the specific resistance of the membrane."
                """@ARTICLE{1339484,
                author={Correa, J.M. and Farret, F.A. and Canha, L.N. and Simoes, M.G.},
                journal={IEEE Transactions on Industrial Electronics}, 
                title={An electrochemical-based fuel-cell model suitable for electrical engineering automation approach}, 
                year={2004},
                volume={51},
                number={5},
                pages={1103-1112},
                keywords={Electrical engineering;Automation;Power system modeling;Testing;Protons;Biomembranes;Predictive models;Voltage;Performance analysis;Costs},
                doi={10.1109/TIE.2004.834972}}"""
                rhonum = 1+(0.03*(I/self.cellArea))+(0.062*((T/303)**2)*((I/self.cellArea)**2.5))
                rhoden = (self.Psi-0.634-(3*(I/self.cellArea)))*np.exp(4.18*((T-303)/T))
                rho = 181.6*(rhonum/rhoden)
                return rho
        def OhmicLoss(self, I, T):
                "Calculate the ohmic loss in the PEMFC."
                """@ARTICLE{1339484,
                author={Correa, J.M. and Farret, F.A. and Canha, L.N. and Simoes, M.G.},
                journal={IEEE Transactions on Industrial Electronics}, 
                title={An electrochemical-based fuel-cell model suitable for electrical engineering automation approach}, 
                year={2004},
                volume={51},
                number={5},
                pages={1103-1112},
                keywords={Electrical engineering;Automation;Power system modeling;Testing;Protons;Biomembranes;Predictive models;Voltage;Performance analysis;Costs},
                doi={10.1109/TIE.2004.834972}}"""
                rho = self.SpecRMemb(I, T)
                Rm = rho * self.membt / self.cellArea
                Loss = I*(Rm + self.Rohm)
                return Loss
        def O2Concentration(self, T, P_O2):
                "Calculate Concentration of O2 at Catalyst Layer"
                """@article{AMPHLETT1996183,
                title = {A model predicting transient responses of proton exchange membrane fuel cells},
                journal = {Journal of Power Sources},
                volume = {61},
                number = {1},
                pages = {183-188},
                year = {1996},
                issn = {0378-7753},
                doi = {https://doi.org/10.1016/S0378-7753(96)02360-9},
                url = {https://www.sciencedirect.com/science/article/pii/S0378775396023609},
                author = {J.C. Amphlett and R.F. Mann and B.A. Peppley and P.R. Roberge and A. Rodrigues},
                keywords = {Proton exchange membrane fuel cells, Cell voltage, Heat losses},
                }"""   
                C_O2 = (P_O2)/(5.08e06*np.exp(-498/T))
                return C_O2
        def ActivationLoss(self, I):
                "Calculate the activation loss in the PEMFC."
                """@article{AMPHLETT1996183,
                title = {A model predicting transient responses of proton exchange membrane fuel cells},
                journal = {Journal of Power Sources},
                volume = {61},
                number = {1},
                pages = {183-188},
                year = {1996},
                issn = {0378-7753},
                doi = {https://doi.org/10.1016/S0378-7753(96)02360-9},
                url = {https://www.sciencedirect.com/science/article/pii/S0378775396023609},
                author = {J.C. Amphlett and R.F. Mann and B.A. Peppley and P.R. Roberge and A. Rodrigues},
                keywords = {Proton exchange membrane fuel cells, Cell voltage, Heat losses},
                }"""      
                Loss = self.B*np.log((I+self.XOverI)/self.Iden)
                return Loss
        def ConcentrationLoss(self, I, T):
                "Calculate the concentration loss in the PEMFC."
                """@article{ROWE200182,
                title = {Mathematical modeling of proton exchange membrane fuel cells},
                journal = {Journal of Power Sources},
                volume = {102},
                number = {1},
                pages = {82-96},
                year = {2001},
                issn = {0378-7753},
                doi = {https://doi.org/10.1016/S0378-7753(01)00798-4},
                url = {https://www.sciencedirect.com/science/article/pii/S0378775301007984},
                author = {Andrew Rowe and Xianguo Li},
                keywords = {Proton exchange membrane (PEM), Electrodes, Catalyst layers, Fuel cells, Modelling},
                }"""     
                Loss = -self.D*np.log(1-(I/(self.Ilim)))
                return Loss
        def StackVoltage(self, I, T, P_O2, P_H2, P_H2O):
                "Calculate the stack voltage of the PEMFC."    
                E = self.NerstVoltage(P_O2, P_H2, P_H2O, T)
                V = (E - self.OhmicLoss(I, T) - self.ActivationLoss(I) - self.ConcentrationLoss(I, T)) * self.numCells
                return V

"Activiation Loss Coefficients come from the following paper:"
"""@article{haddad2024parameters,
  title={Parameters optimization of PEMFC model based on gazelle optimization algorithm},
  author={Haddad, Sofiane and Benghanem, Mohamed and Hassan, Belqees and Soukkou, Ammar and Lekouaghet, Badis and Soukkou, Yassine},
  journal={International Journal of Hydrogen Energy},
  volume={87},
  pages={214--226},
  year={2024},
  publisher={Elsevier}
}"""

def PSO_PEMFC(Class, cellArea, membt, numCells, T, P_H2, P_O2, P_H2O, Particles, Parameters, TOL, Data, Initialization=None, C1 = 1.5, C2 = 1.5, w = 0.5):
        "This function is a placeholder for the PSO algorithm to optimize the PEMFC parameters."
        # Implement the PSO algorithm here to optimize the parameters of the PEMFC model.
        if Initialization is None:
                particles = np.random.uniform(low = -1, high = 1, size= (Parameters, Particles))
                offset = np.ones((1,particles.shape[0]))       # Offset to ensure parameters are positive
                particles[:,0] = particles[:,0] + offset * 60   # Ensure the first parameter is positive
                particles[:,1] = particles[:,1] + offset  # Ensure the second parameter is positive
        else:
                particles = Initialization*np.ones((Parameters, Particles-1)) 
                Pertubation = np.random.uniform(low = -0.5, high = 0.5, size= (Parameters, Particles-1))  # Random perturbation 
                particles = particles + Pertubation   # Add some random perturbation to the initialization
                particles = np.hstack((particles, Initialization))  # Add a row of zeros for the last parameter

        gloss = np.inf
        ploss = np.ones((1,Particles))*np.inf
        g = np.zeros((Parameters,1))
        p = np.zeros((Parameters,Particles))
        
        for i in range(particles.shape[1]):
                stack = Class(cellArea, membt, numCells, *particles[:,i])
                polarcurve = [stack.StackVoltage(I, T, P_O2, P_H2, P_H2O) for I in Data[0]]
                del stack
                # Calculate the error between the model and the datasheet
                loss = np.sum((polarcurve - Data[1])**2)
                if loss < gloss:
                        gloss = loss
                        g[:,0] = particles[:,i]
                ploss[0,i] = loss
                p[:,i] = particles[:,i]
        V = np.random.uniform(low = -1, high = 1, size= (Parameters, Particles))
        print(gloss)
        count = 0
        while gloss > TOL:
                particles += V
                for j in range(particles.shape[1]):
                        stack = Class(cellArea, membt, numCells, *particles[:,j])
                        polarcurve = [stack.StackVoltage(I, T, P_O2, P_H2, P_H2O) for I in Data[0]]
                        del stack
                        # Calculate the error between the model and the datasheet
                        loss = np.sum((polarcurve - Data[1])**2)
                        if loss < gloss:
                                gloss = loss
                                g[:,0] = particles[:,j]
                        if loss < ploss[0,j]:
                                ploss[0,j] = loss
                                p[:,j] = particles[:,j]
                epsilon = np.random.rand(3)
                V = ((((epsilon[0]+1)/2)*V)+(C1*epsilon[1]*(p - particles))+(C2*epsilon[2]*(g-particles)))
                count += 1
                print(f"Iter {count}: Current Global Loss = {gloss}")
                if count%2000 == 0:
                        decide = None
                        while ((decide != "y") and (decide != "n")):
                                decide = str(input("PSO is at 2000 itertions, Continue? [y/n]: "))
                                if ((decide != "y") and (decide != "n")):
                                        print("Invalid Response")
                        if decide == "n":
                                break
        print(g)
        return g

        

        # Initialize Global and Personal Bests
                        
                        
        



Datasheet = np.array([[0, 5, 10, 20, 30, 40],[29.1, 22.4, 20.8, 19.5, 18.7, 18]])
Initialization = np.array([47.03, 0.448, -0.00278, 0.0934, 0.0523, 14.03, 0.0244]).reshape(7,1)  # Example initialization
cellArea = 75  # Cell area in cm^2
membt = 25E-6  # Membrane thickness in meters
numCells = 30  # Number of cells in the stack
temperature = 335.15  # Temperature in Kelvin
P_O2 = 0.21 # Partial pressure of O2
P_H2 = 0.55 # Partial pressure of H2
P_H2O = 1  # Partial pressure of H2O
parameters = PSO_PEMFC(PEMFC, cellArea, membt, numCells, temperature, P_O2, P_H2, P_H2O, Particles=1000, Parameters=7, TOL=1E-3, Data=Datasheet, Initialization=Initialization)
current = np.linspace(0, 46.5, 1000) # Current drawn from the fuel cell
cell = PEMFC(cellArea=76, membt=25E-6, numCells=30, Ilim = parameters[0,0], XOverI=parameters[1,0], Rohm=parameters[2,0], B=parameters[3,0], Iden=parameters[4,0], Psi=parameters[5,0], D=parameters[6,0])
#cell = PEMFC(cellArea=76, membt=25E-6, numCells=30, Ilim = 47, XOverI=0.158, Rohm=2.7155E-3, B=0.06, Iden=0.004)
voltages = [cell.StackVoltage(I, temperature, P_O2, P_H2, P_H2O) for I in current]
plt.figure(figsize=(10, 6))
plt.plot(current, voltages, label='Stack Voltage', color='blue')
plt.scatter(Datasheet[0], Datasheet[1], color='red', label='Datasheet Values', marker='x')
plt.title('PEMFC Stack Voltage vs Current')
plt.xlabel('Current (A)')
plt.ylabel('Stack Voltage (V)')
plt.grid()
plt.legend()
plt.show()
# The plot shows the relationship between current and stack voltage for the PEMFC model.
