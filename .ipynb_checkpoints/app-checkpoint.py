{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "00743d6c-886b-4965-9b06-12f64986f6a8",
   "metadata": {},
   "outputs": [],
   "source": [
    "import pickle\n",
    "import numpy as np\n",
    "from flask import Flask, render_template, request\n",
    "\n",
    "app = Flask(__name__)\n",
    "\n",
    "# Load files\n",
    "model = pickle.load(open(\"xgb.pkl\", \"rb\"))\n",
    "preprocessor = pickle.load(open(\"preprocesser.pkl\", \"rb\"))\n",
    "label_encoder = pickle.load(open(\"label_encoder.pkl\", \"rb\"))\n",
    "\n",
    "@app.route(\"/\")\n",
    "def home():\n",
    "    return render_template(\"index.html\")\n",
    "\n",
    "@app.route(\"/predict\", methods=[\"POST\"])\n",
    "def predict():\n",
    "    N = float(request.form[\"N\"])\n",
    "    P = float(request.form[\"P\"])\n",
    "    K = float(request.form[\"K\"])\n",
    "    temperature = float(request.form[\"temperature\"])\n",
    "    humidity = float(request.form[\"humidity\"])\n",
    "    ph = float(request.form[\"ph\"])\n",
    "    rainfall = float(request.form[\"rainfall\"])\n",
    "\n",
    "    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])\n",
    "    transformed = preprocessor.transform(features)\n",
    "    prediction = model.predict(transformed)\n",
    "    crop = label_encoder.inverse_transform(prediction)\n",
    "\n",
    "    return render_template(\"index.html\", result=crop[0])\n",
    "\n",
    "if __name__ == \"__main__\":\n",
    "    app.run(debug=True)\n"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.19"
  },
  "widgets": {
   "application/vnd.jupyter.widget-state+json": {
    "state": {},
    "version_major": 2,
    "version_minor": 0
   }
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
