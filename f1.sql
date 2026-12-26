SELECT current_setting('server_version') AS version, current_setting('port') AS port;

CREATE ROLE f1_user LOGIN PASSWORD 'your_password_here';


CREATE DATABASE f1 OWNER f1_user;