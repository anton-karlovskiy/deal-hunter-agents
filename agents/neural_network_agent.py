from agents.agent import Agent
from agents.deep_neural_network import DeepNeuralNetworkInference

MODEL_PATH = "deep_neural_network.pth"


class NeuralNetworkAgent(Agent):
    name = "Neural Network Agent"
    color = Agent.MAGENTA

    def __init__(self):
        self.log("Neural Network Agent is initializing")
        self.neural_network = DeepNeuralNetworkInference()
        self.neural_network.setup()
        self.neural_network.load(MODEL_PATH)
        self.log("Neural Network Agent is ready and weights are loaded")

    def price(self, description: str) -> float:
        self.log("Neural Network Agent is starting a prediction")
        result = self.neural_network.inference(description)
        self.log(f"Neural Network Agent completed - predicting ${result:.2f}")
        return result
