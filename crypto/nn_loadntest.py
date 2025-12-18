from nn_price_prediction import Nn_price_prediction, test, fill_data_to_tensor

if __name__ == "__main__":
    try:
        net = Nn_price_prediction()
        net.load_weight("model_with_acc_51.510749564206854.pth")
        test_loader = fill_data_to_tensor("2025-11-15 00:00:00", 5000, melange=False, train=False)
        precision = test(net, test_loader, 0.6)
        print("pourcentage de réussite : ",test(net, test_loader))
    except Exception as e:
        print(e)
    else:
        print("everything went as planned")