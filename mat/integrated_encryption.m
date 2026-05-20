function integrated_encryption()
    clc; clear; close all;

    %% 1. READ IMAGE & PREPROCESS
    filename = 'C:\Users\naizan\Desktop\projects\minimini\mat\lena.png'; % Ensure this file exists in path
    if ~exist(filename, 'file')
        error('Image file %s not found. Please provide a test image.', filename);
    end
    
    img = im2uint8(imread(filename));
    [M, N, C] = size(img);
    if M ~= N
        dim = min(M, N);
        img = img(1:dim, 1:dim, :);
        [M, N, C] = size(img);
    end
    total = M * N;

    %% 2. SPLIT CHANNELS
    R = img(:,:,1); G = img(:,:,2); B = img(:,:,3);

    %% 3. CALL MACHINE LEARNING MODEL
    fprintf('Calling Machine Learning Model for map selection...\n');
    try
        % MATLAB calls the Python bridge
        % Use absolute path for ml_bridge.py
        current_dir = fileparts(mfilename('fullpath'));
        project_root = fileparts(current_dir); % Root is the parent of mat/
        bridge_path = fullfile(project_root, 'ml_bridge.py');
        
        % Pass project_root and image_path to Python
        prediction = pyrunfile(bridge_path, "prediction", ...
                               image_path=filename, project_root=project_root);
        predicted_map = char(prediction);
        fprintf('Model Predicted Best Map: %s\n', predicted_map);
    catch ME
        fprintf('Error calling Python model: %s\n', ME.message);
        fprintf('Falling back to default map: Lorenz\n');
        predicted_map = 'Lorenz';
    end

    %% 4. TENT MAP GENERATION
    mu = 1.99; x0 = 0.3456;
    tent = zeros(total * 8, 1); tent(1) = x0;
    for i = 2:length(tent)
        if tent(i-1) < 0.5
            tent(i) = mu * tent(i-1);
        else
            tent(i) = mu * (1 - tent(i-1));
        end
    end
    tent_key = uint8(mod(floor(tent(1:total) * 1e6), 256));
    perm_seq = tent(1:total * 8);

    %% 5. CONFUSION STAGE 1 & 2 (Bit Permutation & Rotation)
    R = bit_perm(R, perm_seq);
    G = bit_perm(G, perm_seq);
    B = bit_perm(B, perm_seq);

    R = bit_rot(R, tent_key);
    G = bit_rot(G, tent_key);
    B = bit_rot(B, tent_key);

    %% 6. DIFFUSION STAGE 1 (Tent XOR)
    R = bitxor(R, reshape(tent_key, M, N));
    G = bitxor(G, reshape(tent_key, M, N));
    B = bitxor(B, reshape(tent_key, M, N));

    %% 7. INTER-CHANNEL DEPENDENCY (Hamming Distance)
    HD_RG = bitxor(R, G);
    HD_GB = bitxor(G, B);
    HD_BR = bitxor(B, R);
    Hd_image=cat(3, HD_RG,HD_GB,HD_BR);
    imwrite(Hd_image,"HDIMAGES.png");
    % LOGISTIC MAP for Hamming Modification
    r_log = 3.99; x_log = 0.4567;
    logi = zeros(total, 1);
    for i = 1:total
        x_log = r_log * x_log * (1 - x_log);
        logi(i) = x_log;
    end
    logi_key = uint8(mod(floor(logi * 1e6), 256));
    logi_mask = reshape(logi_key, M, N);

    % Modify Hamming Matrices
    HD1 = bitxor(HD_RG, logi_mask);
    HD2 = bitxor(HD_GB, logi_mask);
    HD3 = bitxor(HD_BR, logi_mask);

    %% 8. DIFFUSION STAGE 2 (Machine Learning Selected Map)
    % This is where the chosen map is applied (e.g., Lorenz)
    fprintf('Applying Diffusion Stage 2 using: %s\n', predicted_map);
    
    K = zeros(total, 1);
    switch predicted_map
        case 'Lorenz'
            sigma=10; beta=8/3; rho=28; dt=0.01;
            x=1; y=1; z=1;
            for i=1:total
                x=x+dt*sigma*(y-x);
                y=y+dt*(x*(rho-z)-y);
                z=z+dt*(x*y-beta*z);
                K(i)=x;
            end
            K_key = uint8(mod(floor(abs(K)*1e6),256));
            
        case 'Gauss'
            x = 0.5234;
            for i=1:total
                if x == 0
                    x = 0.5;
                else
                    x = mod(1/x, 1);
                end
                K(i) = x;
            end
            K_key = uint8(mod(floor(K*255), 256));

        case 'Henon'
            a = 1.4; b = 0.3; x = 0.1; y = 0.1;
            for i=1:total
                x_new = 1 - a*x^2 + y;
                y = b*x;
                x = x_new;
                K(i) = x;
            end
            % Normalize Henon (-1.5 to 1.5 approx)
            K_norm = (K + 1.5) / 3.0;
            K_key = uint8(mod(floor(K_norm*255), 256));

        case 'Chebyshev'
            x = 0.7891;
            for i=1:total
                x = cos(3 * acos(x)); % Degree 3
                K(i) = x;
            end
            K_norm = (K + 1) / 2;
            K_key = uint8(mod(floor(K_norm*255), 256));

        case 'Logistic'
            r = 3.99; x = 0.6789;
            for i=1:total
                x = r * x * (1 - x);
                K(i) = x;
            end
            K_key = uint8(mod(floor(K*255), 256));

        case 'Arnold'
             % Arnold's Cat Map (Coordinate-based scrambling)
             N_val = M; % Assumes square image
             out_R = R; out_G = G; out_B = B;
             for i = 0:N_val-1
                 for j = 0:N_val-1
                     x_new = mod(i + j, N_val) + 1;
                     y_new = mod(i + 2*j, N_val) + 1;
                     out_R(x_new, y_new) = R(i+1, j+1);
                     out_G(x_new, y_new) = G(i+1, j+1);
                     out_B(x_new, y_new) = B(i+1, j+1);
                 end
             end
             R = out_R; G = out_G; B = out_B;
             % Skip feedback_diff for Arnold as it is a permutation map
             K_key = zeros(total, 1, 'uint8');
             K_mask = reshape(K_key, M, N); 

        otherwise
            fprintf('Warning: Map "%s" not specifically implemented. Defaulting to Lorenz.\n', predicted_map);
            sigma=10; beta=8/3; rho=28; dt=0.01;
            x=1; y=1; z=1;
            for i=1:total
                x=x+dt*sigma*(y-x);
                y=y+dt*(x*(rho-z)-y);
                z=z+dt*(x*y-beta*z);
                K(i)=x;
            end
            K_key = uint8(mod(floor(abs(K)*1e6),256));
    end
    
    K_mask = reshape(K_key, M, N);
    
    if ~strcmp(predicted_map, 'Arnold')
        R = feedback_diff(R, K_mask);
        G = feedback_diff(G, K_mask);
        B = feedback_diff(B, K_mask);
    end

    %% 9. DIFFUSION STAGE 3 (Final XOR Masking)
    R_final = bitxor(R, HD1);
    G_final = bitxor(G, HD2);
    B_final = bitxor(B, HD3);

    cipher = cat(3, R_final, G_final, B_final);
    
    % Embed the predicted map name into the cipher image
    fprintf('Embedding map name "%s" into cipher image...\n', predicted_map);
    cipher = embed_map_name(cipher, predicted_map);
    
    imwrite(cipher, 'integrated_encrypted.png');
    
    subplot(1,2,1); imshow(img); title('Original');
    subplot(1,2,2); imshow(cipher); title(['Encrypted (', predicted_map, ')']);
    fprintf('Encryption complete. Saved as integrated_encrypted.png\n');
end

%% HELPER FUNCTIONS
function out = bit_perm(ch, seq)
    [M,N]=size(ch);
    bits=de2bi(ch(:),8,'left-msb'); bits=bits(:);
    [~,p]=sort(seq);
    bits=bits(p);
    bits=reshape(bits,[],8);
    out=reshape(uint8(bi2de(bits,'left-msb')),M,N);
end

function out = bit_rot(ch, key)
    [M,N]=size(ch); f=ch(:);
    for i=1:length(f)
        s=mod(double(key(i)),8);
        f(i)=bitor(bitshift(f(i),s),bitshift(f(i),s-8));
    end
    out=reshape(f,M,N);
end

function out = feedback_diff(ch, L)
    [M,N]=size(ch); f=ch(:); L=L(:);
    c=zeros(size(f),'uint8');
    c(1)=bitxor(f(1),L(1));
    for i=2:length(f)
        c(i)=bitxor(bitxor(f(i),L(i)),c(i-1));
    end
    out=reshape(c,M,N);
end
