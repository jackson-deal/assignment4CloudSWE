var MAX_BYTES = 6 * 1024 * 1024;
var ALLOWED_TYPES = ["image/jpeg", "image/png", "image/bmp", "image/webp"];

var uploadForm = document.getElementById("uploadForm");
var imageInput = document.getElementById("imageInput");
var classifyButton = document.getElementById("classifyButton");
var preview = document.getElementById("preview");
var statusLine = document.getElementById("status");
var answer = document.getElementById("answer");

function showPreview()
{
    preview.innerHTML = "";

    var file = imageInput.files[0];

    if (!file)
    {
        return;
    }

    var picture = document.createElement("img");
    picture.src = URL.createObjectURL(file);
    preview.appendChild(picture);
}

function sendImage(event)
{
    event.preventDefault();

    var file = imageInput.files[0];

    answer.textContent = "";

    if (!file)
    {
        statusLine.textContent = "Please choose a file first.";
        return;
    }

    if (ALLOWED_TYPES.indexOf(file.type) === -1)
    {
        statusLine.textContent = "That file type is not supported. Use JPEG, PNG, BMP or WEBP.";
        return;
    }

    if (file.size > MAX_BYTES)
    {
        statusLine.textContent = "That image is larger than 6 MB.";
        return;
    }

    if (file.size === 0)
    {
        statusLine.textContent = "That file is empty.";
        return;
    }

    var data = new FormData();
    data.append("image", file);

    statusLine.textContent = "Classifying...";
    classifyButton.disabled = true;

    fetch("/predict", { method: "POST", body: data })
        .then(function (response)
        {
            return response.json();
        })
        .then(function (result)
        {
            classifyButton.disabled = false;

            if (result.error)
            {
                statusLine.textContent = result.error;
                return;
            }

            statusLine.textContent = "Done.";
            answer.textContent = "This is a " + result.label + " (" + result.confidence + "% confident)";
        })
        .catch(function (error)
        {
            classifyButton.disabled = false;
            statusLine.textContent = "Could not reach the server.";
            console.log(error);
        });
}

imageInput.addEventListener("change", showPreview);
uploadForm.addEventListener("submit", sendImage);
