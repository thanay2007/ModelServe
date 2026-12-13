const response = await fetch("http://localhost:8000/api/v1/models/iris/predict", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    ...(process.env.MODELSERVE_KEY && {Authorization: "Bearer " + process.env.MODELSERVE_KEY})
  },
  body: JSON.stringify({input: [5.1, 3.5, 1.4, 0.2], budget_ms: 100})
})
if (!response.ok) throw Error(await response.text())
console.log(await response.json())
